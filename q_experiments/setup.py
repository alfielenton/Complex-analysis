import numpy as np

class GenerateBinaryData:

    def __init__(self, n_features, up_score_bound, down_score_bound, n_train, n_val, n_test):

        self.n_features = n_features
        self.up_score_bound = up_score_bound
        self.down_score_bound = down_score_bound
        self.n_train = n_train
        self.n_val = n_val
        self.n_test = n_test

        self.up_scores = np.random.randint(1, self.up_score_bound, n_features)
        self.down_scores = np.random.randint(self.down_score_bound, 0, n_features)
        self.scores = np.stack([self.down_scores, self.up_scores], axis=0)

        self.min_score = self.down_scores.sum()
        self.max_score = self.up_scores.sum()
        
        self.train_in = np.random.randint(0, 2, (self.n_train, self.n_features))
        self.val_in = np.random.randint(0, 2, (self.n_val, self.n_features))
        self.test_in = np.random.randint(0, 2, (self.n_test, self.n_features))

        train_scores = np.zeros_like(self.train_in)
        val_scores = np.zeros_like(self.val_in)
        test_scores = np.zeros_like(self.test_in)

        for i, d in enumerate(self.train_in):
            train_scores[i] = self.scores[d, np.arange(self.n_features)]

        for i, d in enumerate(self.val_in):
            val_scores[i] = self.scores[d, np.arange(self.n_features)]

        for i, d in enumerate(self.test_in):
            test_scores[i] = self.scores[d, np.arange(self.n_features)]

        train_totals = train_scores.sum(axis=1)
        val_totals = val_scores.sum(axis=1)
        test_totals = test_scores.sum(axis=1)

        self.train_label_probs = (train_totals - self.min_score) / (self.max_score - self.min_score)
        self.val_label_probs = (val_totals - self.min_score) / (self.max_score - self.min_score)
        self.test_label_probs = (test_totals - self.min_score) / (self.max_score - self.min_score)
        
        self.train_label = np.zeros(self.n_train)
        self.train_label[self.train_label_probs > 0.5] = 1

        self.val_label = np.zeros(self.n_val)
        self.val_label[self.val_label_probs > 0.5] = 1

        self.test_label = np.zeros(self.n_test)
        self.test_label[self.test_label_probs > 0.5] = 1
