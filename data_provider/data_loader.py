import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
from data_provider.m4 import M4Dataset, M4Meta
import warnings
import torch

warnings.filterwarnings('ignore')


class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        # self.percent = percent
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp


    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size is None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent
        self.root_path = root_path
        self.data_path = data_path

        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        self.retrieved_text_summary_cols = [
            c for c in df_raw.columns
            if c.startswith('retrieved_text_summary_')
        ]

        self.retrieved_text_cols = [
            c for c in df_raw.columns
            if c.startswith('retrieved_text_')
            and not c.startswith('retrieved_text_summary_')
        ]

        self.retrieved_future_cols = [
            c for c in df_raw.columns
            if c.startswith('retrieved_future_value_')
        ]

        self.final_search_cols = [
            c for c in df_raw.columns
            if c.startswith('Final_Search')
        ]

        self.row_summary_cols = [
            c for c in df_raw.columns
            if c.startswith('summary_')
        ]

        exclude_cols = (
            ['date']
            + self.retrieved_text_summary_cols
            + self.retrieved_text_cols
            + self.retrieved_future_cols
            + self.final_search_cols
            + self.row_summary_cols
        )

        numeric_cols = [
            c for c in df_raw.columns
            if c not in exclude_cols
        ]
        print("numeric_cols:", numeric_cols)

        if self.target in numeric_cols:
            numeric_cols.remove(self.target)
            numeric_cols.append(self.target)

        keep_cols = (
            ['date']
            + numeric_cols
            + self.row_summary_cols
            + self.retrieved_text_summary_cols
            + self.retrieved_future_cols
        )

        df_raw = df_raw[keep_cols]

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test

        border1s = [
            0,
            num_train - self.seq_len,
            len(df_raw) - num_test - self.seq_len,
        ]

        border2s = [
            num_train,
            num_train + num_vali,
            len(df_raw),
        ]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features in ['M', 'MS']:
            df_data = df_raw[numeric_cols]
            self.feature_cols = numeric_cols
        elif self.features == 'S':
            df_data = df_raw[[self.target]]
            self.feature_cols = [self.target]
        else:
            raise ValueError(f"Unsupported features type: {self.features}")

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2].copy()
        df_stamp['date'] = pd.to_datetime(df_stamp['date'])

        if self.timeenc == 0:
            df_stamp['month'] = df_stamp['date'].apply(lambda row: row.month)
            df_stamp['day'] = df_stamp['date'].apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp['date'].apply(lambda row: row.weekday())
            df_stamp['hour'] = (
                0 if self.freq in ['w', 'week', 'weekly', 'm', 'month', 'monthly']
                else df_stamp['date'].apply(lambda row: row.hour)
            )
            data_stamp = df_stamp.drop(columns=['date']).values

        elif self.timeenc == 1:
            data_stamp = time_features(
                pd.to_datetime(df_stamp['date'].values),
                freq=self.freq
            )
            data_stamp = data_stamp.transpose(1, 0)

        else:
            raise ValueError(f"Unsupported timeenc: {self.timeenc}")

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        self.row_summary_data = (
            df_raw[self.row_summary_cols]
            .fillna('')
            .astype(str)
            .iloc[border1:border2]
            .reset_index(drop=True)
        )

        self.retrieved_text_summary_data = (
            df_raw[self.retrieved_text_summary_cols]
            .fillna('')
            .astype(str)
            .iloc[border1:border2]
            .reset_index(drop=True)
        )

        self.retrieved_future_data = (
            df_raw[self.retrieved_future_cols]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype(np.float32)
            .iloc[border1:border2]
            .reset_index(drop=True)
        )

        self.feature_to_row_summary_col = {}
        for feat in self.feature_cols:
            col = f"summary_{feat}"
            self.feature_to_row_summary_col[feat] = (
                col if col in self.row_summary_cols else None
            )

        self.feature_to_text_summary_cols = {}
        for feat in self.feature_cols:
            cols = []
            prefix = f"retrieved_text_summary_{feat}_"

            for c in self.retrieved_text_summary_cols:
                if c.startswith(prefix):
                    tail = c[len(prefix):]
                    parts = tail.rsplit('_', 1)

                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        k = int(parts[0])
                        h = int(parts[1])
                        cols.append((c, k, h))

            cols = [
                c for c, _, _ in sorted(cols, key=lambda x: (x[1], x[2]))
            ]

            self.feature_to_text_summary_cols[feat] = cols

        self.feature_to_retrieved_future_cols = {}
        for feat in self.feature_cols:
            cols = []
            prefix = f"retrieved_future_value_{feat}_"

            for c in self.retrieved_future_cols:
                if c.startswith(prefix):
                    tail = c[len(prefix):]
                    parts = tail.rsplit('_', 1)

                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        k = int(parts[0])
                        h = int(parts[1])
                        cols.append((c, k, h))

            cols = [
                c for c, _, _ in sorted(cols, key=lambda x: (x[1], x[2]))
            ]

            self.feature_to_retrieved_future_cols[feat] = cols

        print("feature_cols:", self.feature_cols)
        print("row_summary_cols:", self.row_summary_cols)
        print("retrieved_text_summary_cols:", len(self.retrieved_text_summary_cols))
        print("retrieved_future_cols:", len(self.retrieved_future_cols))
        print("feature_to_row_summary_col:", self.feature_to_row_summary_col)
        print("feature_to_text_summary_cols counts:",
              {k: len(v) for k, v in self.feature_to_text_summary_cols.items()})
        print("feature_to_retrieved_future_cols counts:",
              {k: len(v) for k, v in self.feature_to_retrieved_future_cols.items()})

    def _get_summary_text(self, feat_name, s_begin):
        row_summary_col = self.feature_to_row_summary_col.get(feat_name, None)

        if row_summary_col is not None and row_summary_col in self.row_summary_data.columns:
            value = self.row_summary_data[row_summary_col].iloc[s_begin]

            if pd.notna(value) and str(value).strip():
                return str(value).strip()

        text_cols = self.feature_to_text_summary_cols.get(feat_name, [])

        if len(text_cols) == 0:
            return ""

        row = self.retrieved_text_summary_data.iloc[s_begin]

        values = []
        seen = set()

        for col in text_cols:
            value = row[col]

            if pd.isna(value):
                continue

            value = str(value).strip()

            if len(value) == 0 or value.lower() == 'nan':
                continue

            if value not in seen:
                values.append(value)
                seen.add(value)

        return " ".join(values)

    def _get_retrieved_future(self, feat_name, s_begin):
        future_cols = self.feature_to_retrieved_future_cols.get(feat_name, [])

        if len(future_cols) == 0:
            return torch.zeros((0, self.pred_len), dtype=torch.float32)

        values = (
            self.retrieved_future_data
            .loc[s_begin, future_cols]
            .values
            .astype(np.float32)
        )

        if len(values) % self.pred_len != 0:
            raise ValueError(
                f"Retrieved future column count for {feat_name} is not divisible by pred_len. "
                f"num_cols={len(values)}, pred_len={self.pred_len}"
            )

        return torch.tensor(
            values.reshape(-1, self.pred_len),
            dtype=torch.float32
        )

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        seq_x = torch.tensor(np.asarray(seq_x, dtype=np.float32))
        seq_y = torch.tensor(np.asarray(seq_y, dtype=np.float32))
        seq_x_mark = torch.tensor(np.asarray(seq_x_mark, dtype=np.float32))
        seq_y_mark = torch.tensor(np.asarray(seq_y_mark, dtype=np.float32))

        feat_name = self.feature_cols[feat_id]

        aux_input = {
            'summary_text': self._get_summary_text(feat_name, s_begin),
            'retrieved_future': self._get_retrieved_future(feat_name, s_begin),
            'feature_name': feat_name,
            'sample_start': int(s_begin),
        }

        return seq_x, seq_y, seq_x_mark, seq_y_mark, aux_input

    def __len__(self):
        return (
            len(self.data_x)
            - self.seq_len
            - self.pred_len
            + 1
        ) * len(self.feature_cols)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_M4(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=False, inverse=False, timeenc=0, freq='15min',
                 seasonal_patterns='Yearly'):
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.root_path = root_path

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]

        self.seasonal_patterns = seasonal_patterns
        self.history_size = M4Meta.history_size[seasonal_patterns]
        self.window_sampling_limit = int(self.history_size * self.pred_len)
        self.flag = flag

        self.__read_data__()

    def __read_data__(self):
        # M4Dataset.initialize()
        if self.flag == 'train':
            dataset = M4Dataset.load(training=True, dataset_file=self.root_path)
        else:
            dataset = M4Dataset.load(training=False, dataset_file=self.root_path)
        training_values = np.array(
            [v[~np.isnan(v)] for v in
             dataset.values[dataset.groups == self.seasonal_patterns]])  # split different frequencies
        self.ids = np.array([i for i in dataset.ids[dataset.groups == self.seasonal_patterns]])
        self.timeseries = [ts for ts in training_values]

    def __getitem__(self, index):
        insample = np.zeros((self.seq_len, 1))
        insample_mask = np.zeros((self.seq_len, 1))
        outsample = np.zeros((self.pred_len + self.label_len, 1))
        outsample_mask = np.zeros((self.pred_len + self.label_len, 1))  # m4 dataset

        sampled_timeseries = self.timeseries[index]
        cut_point = np.random.randint(low=max(1, len(sampled_timeseries) - self.window_sampling_limit),
                                      high=len(sampled_timeseries),
                                      size=1)[0]

        insample_window = sampled_timeseries[max(0, cut_point - self.seq_len):cut_point]
        insample[-len(insample_window):, 0] = insample_window
        insample_mask[-len(insample_window):, 0] = 1.0
        outsample_window = sampled_timeseries[
                           cut_point - self.label_len:min(len(sampled_timeseries), cut_point + self.pred_len)]
        outsample[:len(outsample_window), 0] = outsample_window
        outsample_mask[:len(outsample_window), 0] = 1.0
        return insample, outsample, insample_mask, outsample_mask

    def __len__(self):
        return len(self.timeseries)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def last_insample_window(self):
        """
        The last window of insample size of all timeseries.
        This function does not support batching and does not reshuffle timeseries.

        :return: Last insample window of all timeseries. Shape "timeseries, insample size"
        """
        insample = np.zeros((len(self.timeseries), self.seq_len))
        insample_mask = np.zeros((len(self.timeseries), self.seq_len))
        for i, ts in enumerate(self.timeseries):
            ts_last_window = ts[-self.seq_len:]
            insample[i, -len(ts):] = ts_last_window
            insample_mask[i, -len(ts):] = 1.0
        return insample, insample_mask

