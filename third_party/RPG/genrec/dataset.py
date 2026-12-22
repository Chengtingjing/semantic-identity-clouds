# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from logging import getLogger
from datasets import Dataset


class AbstractDataset:
    def __init__(self, config: dict):
        self.config = config
        self.accelerator = self.config['accelerator']
        self.logger = getLogger()

        self.all_item_seqs = {}
        self.all_item_time_seqs = {}
        self.id_mapping = {
            'user2id': {'[PAD]': 0},
            'item2id': {'[PAD]': 0},
            'id2user': ['[PAD]'],
            'id2item': ['[PAD]']
        }
        self.item2meta = None
        self.split_data = None

    def __str__(self) -> str:
        return f'[Dataset] {self.__class__.__name__}\n' \
                f'\tNumber of users: {self.n_users}\n' \
                f'\tNumber of items: {self.n_items}\n' \
                f'\tNumber of interactions: {self.n_interactions}\n' \
                f'\tAverage item sequence length: {self.avg_item_seq_len}'

    @property
    def n_users(self):
        """
        Returns the number of users in the dataset.

        Returns:
            int: The number of users in the dataset.
        """
        return len(self.user2id)

    @property
    def n_items(self):
        """
        Returns the total number of items in the dataset.

        Returns:
            int: The number of items in the dataset.
        """
        return len(self.item2id)

    @property
    def n_interactions(self):
        """
        Returns the total number of interactions in the dataset.

        Returns:
            int: The total number of interactions.
        """
        n_inters = 0
        for user in self.all_item_seqs:
            n_inters += len(self.all_item_seqs[user])
        return n_inters

    @property
    def avg_item_seq_len(self):
        """
        Returns the average length of item sequences in the dataset.

        Returns:
            float: The average length of item sequences.
        """
        return self.n_interactions / self.n_users

    @property
    def user2id(self):
        """
        Returns the user-to-id mapping.

        Returns:
            dict: The user-to-id mapping.
        """
        return self.id_mapping['user2id']

    @property
    def item2id(self):
        """
        Returns the item-to-id mapping.

        Returns:
            dict: The item-to-id mapping.
        """
        return self.id_mapping['item2id']

    def _download_and_process_raw(self):
        """
        This method should be implemented in the subclass.
        It is responsible for downloading and processing the raw data.
        """
        raise NotImplementedError('This method should be implemented in the subclass')

    def _leave_one_out(self):
        """
        Splits the dataset into train, validation, and test sets using the leave-one-out strategy.

        Returns:
            dict: A dictionary containing the train, validation, and test datasets.
                  Each dataset is represented as a dictionary with 'user' and 'item_seq' keys.
                  The 'user' key contains a list of users, and the 'item_seq' key contains a list of item sequences.
        """
        datasets = {'train': {'user': [], 'item_seq': []},
                    'val': {'user': [], 'item_seq': []},
                    'test': {'user': [], 'item_seq': []}}
        for user in self.all_item_seqs:
            datasets['test']['user'].append(user)
            datasets['test']['item_seq'].append(self.all_item_seqs[user])
            if len(self.all_item_seqs[user]) > 1:
                datasets['val']['user'].append(user)
                datasets['val']['item_seq'].append(self.all_item_seqs[user][:-1])
            if len(self.all_item_seqs[user]) > 2:
                datasets['train']['user'].append(user)
                datasets['train']['item_seq'].append(self.all_item_seqs[user][:-2])
        for split in datasets:
            datasets[split] = Dataset.from_dict(datasets[split])
        return datasets

    def _temporal_holdout(self):
        """
        Split by global interaction time. Train uses only interactions before the
        validation cutoff; validation and test are rolling next-item examples
        from later time windows.
        """
        if not getattr(self, 'all_item_time_seqs', None):
            raise ValueError('Temporal split requires all_item_time_seqs with timestamps.')

        val_fraction = float(self.config.get('temporal_val_fraction', 0.1))
        test_fraction = float(self.config.get('temporal_test_fraction', 0.1))
        if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
            raise ValueError(
                'temporal_val_fraction and temporal_test_fraction must be positive '
                'and sum to less than 1.'
            )

        all_times = []
        for item_time_seq in self.all_item_time_seqs.values():
            all_times.extend([int(t) for _, t in item_time_seq])
        if not all_times:
            raise ValueError('Temporal split found no timestamps.')

        import numpy as np
        val_cutoff = int(np.quantile(all_times, 1.0 - val_fraction - test_fraction))
        test_cutoff = int(np.quantile(all_times, 1.0 - test_fraction))

        datasets = {'train': {'user': [], 'item_seq': []},
                    'val': {'user': [], 'item_seq': []},
                    'test': {'user': [], 'item_seq': []}}

        for user, item_time_seq in self.all_item_time_seqs.items():
            sorted_seq = sorted(item_time_seq, key=lambda x: x[1])
            train_items = [item for item, t in sorted_seq if int(t) <= val_cutoff]
            if len(train_items) > 2:
                datasets['train']['user'].append(user)
                datasets['train']['item_seq'].append(train_items)

            items_so_far = []
            for item, timestamp in sorted_seq:
                timestamp = int(timestamp)
                items_so_far.append(item)
                if len(items_so_far) < 2:
                    continue
                if val_cutoff < timestamp <= test_cutoff:
                    datasets['val']['user'].append(user)
                    datasets['val']['item_seq'].append(list(items_so_far))
                elif timestamp > test_cutoff:
                    datasets['test']['user'].append(user)
                    datasets['test']['item_seq'].append(list(items_so_far))

        for split in datasets:
            datasets[split] = Dataset.from_dict(datasets[split])
        self.log(
            '[DATASET] Temporal split: '
            f'val_cutoff={val_cutoff}, test_cutoff={test_cutoff}, '
            f'train={len(datasets["train"])}, val={len(datasets["val"])}, test={len(datasets["test"])}'
        )
        return datasets

    def split(self):
        """
        Split the dataset into train, validation, and test sets based on the specified split strategy.

        Returns:
            datasets (dict): A dictionary containing the train and test datasets.
        """
        if self.split_data is not None:
            return self.split_data

        split_strategy = self.config['split']
        if split_strategy in ['leave_one_out', 'last_out']:
            datasets = self._leave_one_out()
        elif split_strategy == 'temporal_holdout':
            datasets = self._temporal_holdout()
        else:
            raise NotImplementedError(f'Split strategy [{split_strategy}] not implemented.')

        self.split_data = datasets
        return self.split_data

    def log(self, message, level='info'):
        from genrec.utils import log
        return log(message, self.config['accelerator'], self.logger, level=level)
