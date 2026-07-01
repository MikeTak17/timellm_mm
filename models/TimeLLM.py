import re
from math import sqrt

import torch
import torch.nn as nn

from transformers import (
    LlamaConfig, LlamaModel, LlamaTokenizer,
    GPT2Config, GPT2Model, GPT2Tokenizer,
    BertConfig, BertModel, BertTokenizer
)
from layers.Embed import PatchEmbedding
import transformers
from layers.StandardNorm import Normalize

transformers.logging.set_verbosity_error()


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class PredictionFusionGate(nn.Module):
    def __init__(self, pred_len, d_model, dropout=0.1):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(pred_len * 2 + d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )

    def forward(self, y_pre, y_llm, pre_feat, llm_feat):
        """
        y_pre:   [B, pred_len, 1]
        y_llm:   [B, pred_len, 1]
        pre_feat: [B, d_model]
        llm_feat: [B, d_model]
        """

        y_pre_flat = y_pre.squeeze(-1)
        y_llm_flat = y_llm.squeeze(-1)

        fusion_input = torch.cat(
            [
                y_pre_flat,
                y_llm_flat,
                pre_feat,
                llm_feat
            ],
            dim=-1
        )

        alpha = self.gate(fusion_input).unsqueeze(-1)
        # [B, 1, 1]

        y = alpha * y_pre + (1.0 - alpha) * y_llm

        return y, alpha




class ThreeExpertPredictionFusionGate(nn.Module):
    def __init__(self, pred_len, d_model, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(pred_len * 3 + d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3)
        )

    def forward(self, y_pre, y_llm, y_text, pre_feat, llm_feat, text_feat):
        """
        y_pre:    [B, pred_len, 1]  time-series patch expert
        y_llm:    [B, pred_len, 1]  original mixed prompt LLM expert
        y_text:   [B, pred_len, 1]  retrieved-text-only LLM expert
        pre_feat: [B, d_model]
        llm_feat: [B, d_model]
        text_feat:[B, d_model]
        """
        fusion_input = torch.cat(
            [
                y_pre.squeeze(-1),
                y_llm.squeeze(-1),
                y_text.squeeze(-1),
                pre_feat,
                llm_feat,
                text_feat,
            ],
            dim=-1
        )
        weights = torch.softmax(self.gate(fusion_input), dim=-1).unsqueeze(-1).unsqueeze(-1)
        y_stack = torch.stack([y_pre, y_llm, y_text], dim=1)
        y = (weights * y_stack).sum(dim=1)
        return y, weights.squeeze(-1).squeeze(-1)


class Model(nn.Module):
    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()

        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff
        self.top_k = 5
        self.d_llm = configs.llm_dim
        self.patch_len = configs.patch_len
        self.stride = configs.stride

        self.use_retrieved_text = bool(getattr(configs, 'use_retrieved_text', 1))
        self.use_retrieved_value = bool(getattr(configs, 'use_retrieved_value', 1))
        self.debug_retrieved_text = bool(getattr(configs, 'debug_retrieved_text', 1))
        self.debug_retrieved_text_limit = int(getattr(configs, 'debug_retrieved_text_limit', 3))
        self.debug_retrieved_text_printed = 0

        if configs.llm_model == 'LLAMA':
            self.llama_config = LlamaConfig.from_pretrained('huggyllama/llama-7b')
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = True
            self.llama_config.output_hidden_states = True

            try:
                self.llm_model = LlamaModel.from_pretrained(
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                )
            except EnvironmentError:
                print("Local model files not found. Attempting to download...")
                self.llm_model = LlamaModel.from_pretrained(
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                )

            try:
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:
                print("Local tokenizer files not found. Attempting to download them...")
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=False
                )

        elif configs.llm_model == 'GPT2':
            self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2')
            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = True
            self.gpt2_config.output_hidden_states = True

            try:
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.gpt2_config,
                )
            except EnvironmentError:
                print("Local model files not found. Attempting to download...")
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.gpt2_config,
                )

            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:
                print("Local tokenizer files not found. Attempting to download them...")
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False
                )

        elif configs.llm_model == 'BERT':
            self.bert_config = BertConfig.from_pretrained('google-bert/bert-base-uncased')
            self.bert_config.num_hidden_layers = configs.llm_layers
            self.bert_config.output_attentions = True
            self.bert_config.output_hidden_states = True

            try:
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.bert_config,
                )
            except EnvironmentError:
                print("Local model files not found. Attempting to download...")
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.bert_config,
                )

            try:
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:
                print("Local tokenizer files not found. Attempting to download them...")
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False
                )

        else:
            raise Exception('LLM model is not defined')

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token

        for param in self.llm_model.parameters():
            param.requires_grad = False

        if configs.prompt_domain:
            self.description = configs.content
        else:
            data_name = str(getattr(configs, 'data', '')).lower()
            if 'gasoline' in data_name or 'gas' in data_name or 'petrol' in data_name:
                self.description = (
                    'This is a weekly gasoline retail price forecasting task. '
                    'The target is the future trajectory of gasoline prices. '
                    'Use the historical price sequence as the primary signal and use the retrieved textual context only as auxiliary evidence about oil prices, demand, supply, regulation, refinery conditions, and market volatility.'
                )
            else:
                self.description = (
                    'The Electricity Transformer Temperature (ETT) is a crucial indicator '
                    'in the electric power long-term deployment.'
                )

        self.dropout = nn.Dropout(configs.dropout)

        self.patch_embedding = PatchEmbedding(
            configs.d_model,
            self.patch_len,
            self.stride,
            configs.dropout
        )

        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000

        self.mapping_layer = nn.Linear(
            self.vocab_size,
            self.num_tokens
        )

        self.reprogramming_layer = ReprogrammingLayer(
            configs.d_model,
            configs.n_heads,
            self.d_ff,
            self.d_llm
        )

        self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = self.d_ff * self.patch_nums

        if self.task_name in ['long_term_forecast', 'short_term_forecast']:

            # Time-series patch expert head
            self.output_projection_pre = FlattenHead(
                configs.enc_in,
                self.head_nf,
                self.pred_len,
                head_dropout=configs.dropout
            )

            # LLM semantic expert head
            self.output_projection_llm = nn.Sequential(
                nn.LayerNorm(self.d_ff),
                nn.Linear(self.d_ff, self.d_ff),
                nn.GELU(),
                nn.Dropout(configs.dropout),
                nn.Linear(self.d_ff, self.pred_len)
            )

            # Retrieved-text-only LLM expert head
            self.output_projection_text_llm = nn.Sequential(
                nn.LayerNorm(self.d_ff),
                nn.Linear(self.d_ff, self.d_ff),
                nn.GELU(),
                nn.Dropout(configs.dropout),
                nn.Linear(self.d_ff, self.pred_len)
            )

            # Three-expert prediction-level fusion gate:
            # 1) y_pre: time-series patch expert
            # 2) y_llm: original mixed prompt LLM expert
            # 3) y_text: retrieved-text-only LLM expert, similar to TimeMMD-style text branch
            self.prediction_fusion_gate = ThreeExpertPredictionFusionGate(
                pred_len=self.pred_len,
                d_model=self.d_ff,
                dropout=configs.dropout
            )

        else:
            raise NotImplementedError

        self.normalize_layers = Normalize(configs.enc_in, affine=False)

        self.last_prediction_gate = None
        self.last_y_pre = None
        self.last_y_llm = None
        self.last_y_text_llm = None
        self.last_prediction_weights = None

    def merge_text_window(self, text_seq):
        if text_seq is None:
            return ""

        cleaned = []
        seen = set()

        for x in text_seq:
            if x is None:
                continue

            x = str(x).strip()

            if len(x) == 0:
                continue

            if x.lower() == 'nan':
                continue

            if x not in seen:
                cleaned.append(x)
                seen.add(x)

        return " ".join(cleaned)

    def _debug_print_retrieved_text(self, summary_text, forecast_prompt, retrieved_text_prompt):
        if not self.debug_retrieved_text:
            return

        if self.debug_retrieved_text_printed >= self.debug_retrieved_text_limit:
            return

        print("\n[RetrievedTextDebug] =============================")
        print(f"[RetrievedTextDebug] sample_index={self.debug_retrieved_text_printed}")
        print(f"[RetrievedTextDebug] use_retrieved_text={self.use_retrieved_text}")
        print(f"[RetrievedTextDebug] use_retrieved_value={self.use_retrieved_value}")
        print("[RetrievedTextDebug] summary_text=")
        print(summary_text[:2000] if summary_text else "")
        print("\n[RetrievedTextDebug] retrieved_text_prompt=")
        print(retrieved_text_prompt[:2000] if retrieved_text_prompt else "")
        print("\n[RetrievedTextDebug] forecast_prompt=")
        print(forecast_prompt[:4000] if forecast_prompt else "")
        print("[RetrievedTextDebug] =============================\n")

        self.debug_retrieved_text_printed += 1

    def _prepare_retrieved_text(self, summary_text, max_chunks=2, max_chars=1200):
        if summary_text is None:
            return ""

        text = str(summary_text).strip()
        if len(text) == 0 or text.lower() == 'nan':
            return ""

        text = re.sub(r"\s+", " ", text)

        if len(text) > max_chars:
            text = text[:max_chars]

        chunks = []
        sentence_split = re.split(r'(?<=[.!?])\s+', text)

        if len(sentence_split) > 1:
            chunks = [c.strip() for c in sentence_split if c.strip()]
        else:
            words = text.split()
            if len(words) > 35:
                chunk_size = max(18, len(words) // max_chunks)
                chunks = [
                    " ".join(words[i:i + chunk_size]).strip()
                    for i in range(0, len(words), chunk_size)
                ]
            else:
                chunks = [text]

        keyword_pattern = re.compile(
            r"\b(gasoline|fuel|oil|crude|energy|price|prices|cost|costs|market|demand|supply|volatility|trend|pressure|growth|stability|upward|downward|regime|refinery|import|export|economy)\b",
            re.I,
        )

        selected = []
        for chunk in chunks:
            if not chunk:
                continue
            if keyword_pattern.search(chunk) or len(selected) == 0:
                selected.append(chunk)
            if len(selected) >= max_chunks:
                break

        if not selected:
            selected = [text[:max_chars]]

        cleaned = []
        seen = set()
        for chunk in selected:
            chunk = re.sub(r"\s+", " ", chunk).strip()
            if not chunk:
                continue
            key = chunk.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(chunk)

        return " ".join(cleaned[:max_chunks])

    def build_forecast_prompt(
        self,
        summary_text,
        retrieved_future_text,
        min_values_str,
        max_values_str,
        median_values_str,
        trend_str,
        lags_values_str
    ):
        summary_text = self._prepare_retrieved_text(summary_text)
        if len(summary_text) == 0:
            summary_text = "No retrieved textual context is available."

        if retrieved_future_text is None or len(str(retrieved_future_text).strip()) == 0:
            retrieved_future_text = "No retrieved numerical future horizon is available."

        return (
            "[Retrieved Relevant Event Summary]\n"
            "The following retrieved summaries are associated with historical time-series segments "
            f"that are similar to the current previous {self.seq_len} time steps. "
            "Use them as auxiliary contextual signals for forecasting, not as direct labels.\n\n"
            f"{summary_text}\n\n"

            "[Retrieved Numerical Future Horizons]\n"
            "The following sequences are future horizons following similar retrieved historical segments. "
            "They are references from training-period retrieval memory and should be treated as auxiliary pattern signals, "
            "not copied directly.\n\n"
            f"{retrieved_future_text}\n\n"

            "[Dataset Description]\n"
            f"{self.description}\n\n"

            "[Input Statistics]\n"
            f"- min value: {min_values_str}\n"
            f"- max value: {max_values_str}\n"
            f"- median value: {median_values_str}\n"
            f"- trend of input: {trend_str}\n"
            f"- top 5 lags: {lags_values_str}\n\n"

            "[Forecasting Instruction]\n"
            f"You are forecasting the next {self.pred_len} time steps based on the previous {self.seq_len} time steps. "
            "Use the numerical input sequence as the primary evidence. "
            "Use the retrieved summaries and retrieved numerical horizons only as auxiliary references. "
            "Prioritize the most relevant and specific evidence, and ignore generic or repetitive wording. "
            "Analyze the input statistics, recent trend, lag structure, volatility, possible regime shift, "
            "and any upward or downward pressure suggested by the retrieved context. "
            "Your internal representation should guide the forecasting model toward the most plausible future trajectory. "
            "Do not copy retrieved future values directly. "
            "Do not output text; encode useful forecasting information for prediction.\n\n"

            "[Reference Data]\n"
        )

    def build_retrieved_text_prompt(self, summary_text):
        summary_text = self._prepare_retrieved_text(summary_text)
        if len(summary_text) == 0:
            summary_text = "No retrieved textual context is available."

        return (
            "[Retrieved Text Forecasting Evidence]\n"
            "The following text was retrieved from historical segments that are similar to the current input window.\n"
            "Use only this retrieved text to infer latent forecasting signals.\n\n"
            f"{summary_text}\n\n"
            "[Instruction]\n"
            f"Infer useful signals for forecasting the next {self.pred_len} time steps, including trend bias, "
            "upward pressure, downward pressure, regime shift, and uncertainty. "
            "Do not use retrieved numerical future values. "
            "Do not output natural language; encode the information internally for prediction.\n"
        )

    def format_retrieved_future(self, retrieved_future_b):
        if retrieved_future_b is None:
            return ""

        if not torch.is_tensor(retrieved_future_b):
            retrieved_future_b = torch.tensor(retrieved_future_b)

        if retrieved_future_b.numel() == 0:
            return ""

        arr = retrieved_future_b.detach().float().cpu()

        if arr.dim() == 1:
            arr = arr.reshape(1, -1)

        lines = []

        for k in range(arr.shape[0]):
            values = ", ".join([f"{v:.4f}" for v in arr[k].tolist()])
            lines.append(f"Top-{k + 1} retrieved future horizon: [{values}]")

        return "\n".join(lines)

    def parse_aux_input(self, text, B):
        summary_list = [""] * B
        retrieved_future = None

        if isinstance(text, dict):

            if self.use_retrieved_text:
                raw_summary = text.get('summary_text', [""] * B)

                if isinstance(raw_summary, str):
                    summary_list = [raw_summary] * B
                else:
                    summary_list = list(raw_summary)

            if self.use_retrieved_value:
                retrieved_future = text.get('retrieved_future', None)

        else:
            if self.use_retrieved_text and text is not None:
                summary_list = [
                    self.merge_text_window(text_seq)
                    for text_seq in text
                ]

        if not self.use_retrieved_text:
            summary_list = [""] * B

        if not self.use_retrieved_value:
            retrieved_future = None

        return summary_list, retrieved_future

    def tokenize_to_embeddings(self, text_list, max_length, device):
        encoded = self.tokenizer(
            text_list,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )

        input_ids = encoded.input_ids.to(device)
        attention_mask = encoded.attention_mask.to(device)

        embeddings = self.llm_model.get_input_embeddings()(input_ids)

        return embeddings, attention_mask

    def masked_mean_pooling(self, hidden, mask):
        """
        hidden: [B, L, d]
        mask:   [B, L]
        """
        mask = mask.unsqueeze(-1).float()
        hidden = hidden * mask

        denom = mask.sum(dim=1).clamp(min=1.0)

        return hidden.sum(dim=1) / denom

    def forward(
        self,
        x_enc,
        x_mark_enc,
        x_dec,
        x_mark_dec,
        text=None,
        retrieved_future=None,
        mask=None
    ):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:

            if retrieved_future is not None:
                if isinstance(text, dict):
                    text['retrieved_future'] = retrieved_future
                else:
                    text = {
                        'summary_text': text,
                        'retrieved_future': retrieved_future
                    }

            dec_out = self.forecast(
                x_enc,
                x_mark_enc,
                x_dec,
                x_mark_dec,
                text=text
            )

            return dec_out[:, -self.pred_len:, :]

        return None

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, text=None):
        x_enc = self.normalize_layers(x_enc, 'norm')

        B, T, N = x_enc.size()

        assert N == 1, f"Scheme A expects single-variable input, but got N={N}"

        x_enc_reshaped = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        min_values = torch.min(x_enc_reshaped, dim=1)[0]
        max_values = torch.max(x_enc_reshaped, dim=1)[0]
        medians = torch.median(x_enc_reshaped, dim=1).values
        lags = self.calcute_lags(x_enc_reshaped)
        trends = x_enc_reshaped.diff(dim=1).sum(dim=1)

        batch_summary_prompt, batch_retrieved_future = self.parse_aux_input(text, B)

        forecast_prompt_list = []
        retrieved_text_prompt_list = []

        for b in range(B):
            min_values_str = str(min_values[b].tolist()[0])
            max_values_str = str(max_values[b].tolist()[0])
            median_values_str = str(medians[b].tolist()[0])
            lags_values_str = str(lags[b].tolist())
            trend_str = 'upward' if trends[b] > 0 else 'downward'

            summary_text = batch_summary_prompt[b] if b < len(batch_summary_prompt) else ""

            if batch_retrieved_future is not None:
                retrieved_future_text = self.format_retrieved_future(
                    batch_retrieved_future[b]
                )
            else:
                retrieved_future_text = ""

            forecast_prompt = self.build_forecast_prompt(
                summary_text=summary_text,
                retrieved_future_text=retrieved_future_text,
                min_values_str=min_values_str,
                max_values_str=max_values_str,
                median_values_str=median_values_str,
                trend_str=trend_str,
                lags_values_str=lags_values_str
            )

            retrieved_text_prompt = self.build_retrieved_text_prompt(summary_text)
            forecast_prompt_list.append(forecast_prompt)
            retrieved_text_prompt_list.append(retrieved_text_prompt)
            self._debug_print_retrieved_text(
                summary_text=summary_text,
                forecast_prompt=forecast_prompt,
                retrieved_text_prompt=retrieved_text_prompt,
            )

        prompt_emb, prompt_mask = self.tokenize_to_embeddings(
            forecast_prompt_list,
            max_length=2048,
            device=x_enc.device
        )

        text_prompt_emb, text_prompt_mask = self.tokenize_to_embeddings(
            retrieved_text_prompt_list,
            max_length=1024,
            device=x_enc.device
        )

        source_embeddings = self.mapping_layer(
            self.word_embeddings.permute(1, 0)
        ).permute(1, 0)

        # ==========================================================
        # 1. Time-series patch expert
        # ==========================================================
        x_patch = x_enc.permute(0, 2, 1).contiguous()
        enc_out, n_vars = self.patch_embedding(x_patch.to(torch.bfloat16))
        enc_out = self.reprogramming_layer(
            enc_out,
            source_embeddings,
            source_embeddings
        )

        PRE = enc_out[:, :, :self.d_ff]

        pre_out = torch.reshape(
            PRE,
            (-1, n_vars, PRE.shape[-1], PRE.shape[-2])
        )

        pre_out = pre_out.contiguous()

        y_pre = self.output_projection_pre(pre_out)
        y_pre = y_pre.permute(0, 2, 1).contiguous()
        # [B, pred_len, 1]

        # ==========================================================
        # 2. LLM semantic expert
        # ==========================================================
        llm_hidden = self.llm_model(
            inputs_embeds=prompt_emb,
            attention_mask=prompt_mask
        ).last_hidden_state

        LLME = llm_hidden[:, :, :self.d_ff]

        llm_feat = self.masked_mean_pooling(
            LLME,
            prompt_mask
        )
        # [B, d_ff]

        y_llm = self.output_projection_llm(llm_feat).unsqueeze(-1)
        # [B, pred_len, 1]

        # ==========================================================
        # 3. Retrieved-text-only LLM expert, TimeMMD-style branch
        # ==========================================================
        text_llm_hidden = self.llm_model(
            inputs_embeds=text_prompt_emb,
            attention_mask=text_prompt_mask
        ).last_hidden_state

        TEXT_LLME = text_llm_hidden[:, :, :self.d_ff]

        text_llm_feat = self.masked_mean_pooling(
            TEXT_LLME,
            text_prompt_mask
        )
        # [B, d_ff]

        y_text_llm = self.output_projection_text_llm(text_llm_feat).unsqueeze(-1)
        # [B, pred_len, 1]

        # ==========================================================
        # 4. Prediction-level fusion
        # ==========================================================
        pre_feat = PRE.mean(dim=1)
        # [B, d_ff]

        y_fused, pred_weights = self.prediction_fusion_gate(
            y_pre=y_pre,
            y_llm=y_llm,
            y_text=y_text_llm,
            pre_feat=pre_feat,
            llm_feat=llm_feat,
            text_feat=text_llm_feat
        )

        self.last_prediction_gate = pred_weights.detach()
        self.last_prediction_weights = pred_weights.detach()
        self.last_y_pre = y_pre.detach()
        self.last_y_llm = y_llm.detach()
        self.last_y_text_llm = y_text_llm.detach()

        dec_out = self.normalize_layers(y_fused, 'denorm')

        return dec_out

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(
            x_enc.permute(0, 2, 1).contiguous(),
            dim=-1
        )

        k_fft = torch.fft.rfft(
            x_enc.permute(0, 2, 1).contiguous(),
            dim=-1
        )

        res = q_fft * torch.conj(k_fft)

        corr = torch.fft.irfft(
            res,
            dim=-1
        )

        mean_value = torch.mean(
            corr,
            dim=1
        )

        _, lags = torch.topk(
            mean_value,
            self.top_k,
            dim=-1
        )

        return lags


class ReprogrammingLayer(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        d_keys=None,
        d_llm=None,
        attention_dropout=0.1
    ):
        super(ReprogrammingLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(
            d_model,
            d_keys * n_heads
        )

        self.key_projection = nn.Linear(
            d_llm,
            d_keys * n_heads
        )

        self.value_projection = nn.Linear(
            d_llm,
            d_keys * n_heads
        )

        self.out_projection = nn.Linear(
            d_keys * n_heads,
            d_llm
        )

        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(
            target_embedding
        ).view(B, L, H, -1)

        source_embedding = self.key_projection(
            source_embedding
        ).view(S, H, -1)

        value_embedding = self.value_projection(
            value_embedding
        ).view(S, H, -1)

        out = self.reprogramming(
            target_embedding,
            source_embedding,
            value_embedding
        )

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum(
            "blhe,she->bhls",
            target_embedding,
            source_embedding
        )

        A = self.dropout(
            torch.softmax(scale * scores, dim=-1)
        )

        reprogramming_embedding = torch.einsum(
            "bhls,she->blhe",
            A,
            value_embedding
        )

        return reprogramming_embedding