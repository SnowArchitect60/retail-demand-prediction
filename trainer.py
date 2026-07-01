import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from naira_fl_sdk import FLTrainer, ValidationResult
from model import RetailHybridNet

SEQ_LEN = 28
SEQUENCE_COLUMNS = [f"Sales_t{i}" for i in range(1, SEQ_LEN + 1)]
FEATURE_COLUMNS = [
    "StoreNbr",
    "DayOfWeek",
    "Month",
    "Year",
    "DayOfMonth",
    "WeekOfYear",
    "FamilyCode",
    "OnPromotion",
]
TARGET_COLUMN = "HighDemand"
ALL_COLUMNS = FEATURE_COLUMNS + SEQUENCE_COLUMNS + [TARGET_COLUMN]

def _load_csv(path: Path, feat_mean=None, feat_std=None, seq_mean=None, seq_std=None):
    df = pd.read_csv(path)

    X_feat = torch.tensor(df[FEATURE_COLUMNS].values.astype("float32"))
    X_seq = torch.tensor(df[SEQUENCE_COLUMNS].values.astype("float32"))
    y = torch.tensor(df[TARGET_COLUMN].values.astype("int64"))

    if feat_mean is None:
        feat_mean = X_feat.mean(dim=0)
        feat_std = X_feat.std(dim=0)
        feat_std[feat_std == 0] = 1.0
    X_feat = (X_feat - feat_mean) / feat_std

    if seq_mean is None:
        seq_mean = X_seq.mean()
        seq_std = X_seq.std()
        if seq_std == 0:
            seq_std = torch.tensor(1.0)
    X_seq = (X_seq - seq_mean) / seq_std

    X_seq = X_seq.unsqueeze(-1)

    return X_seq, X_feat, y, feat_mean, feat_std, seq_mean, seq_std

class RetailDemandTrainer(FLTrainer):

    def validate_data(self, data_path: str, hyperparams: dict) -> ValidationResult:
        errors = []
        warnings = []
        dp = Path(data_path)

        train_csv = dp / "train.csv"
        if not train_csv.exists():
            errors.append("Missing required file: train.csv")
        else:
            try:
                df = pd.read_csv(train_csv)
            except Exception as e:
                errors.append(f"Cannot parse train.csv: {e}")
                return ValidationResult(valid=False, errors=errors, warnings=warnings)

            missing_cols = set(ALL_COLUMNS) - set(df.columns)
            if missing_cols:
                errors.append(f"train.csv missing columns: {sorted(missing_cols)}")
            else:
                for col in FEATURE_COLUMNS:
                    if not pd.api.types.is_numeric_dtype(df[col]):
                        errors.append(f"Column '{col}' must be numeric, got {df[col].dtype}")

                for col in SEQUENCE_COLUMNS:
                    if not pd.api.types.is_numeric_dtype(df[col]):
                        errors.append(f"Sequence column '{col}' must be numeric, got {df[col].dtype}")
                        break

                unique_targets = set(df[TARGET_COLUMN].unique())
                if not unique_targets.issubset({0, 1}):
                    errors.append(f"HighDemand must be 0 or 1, got values: {unique_targets}")

                nan_counts = df[ALL_COLUMNS].isna().sum()
                cols_with_nan = nan_counts[nan_counts > 0]
                if len(cols_with_nan) > 0:
                    for col, count in cols_with_nan.items():
                        warnings.append(f"train.csv has {count} NaN values in '{col}'")

                if len(df) < 10:
                    errors.append(f"train.csv has only {len(df)} rows — need at least 10")
                elif len(df) < 100:
                    warnings.append(f"train.csv has only {len(df)} rows — may produce poor quality")

                if len(df) > 0 and unique_targets.issubset({0, 1}):
                    positive_rate = df[TARGET_COLUMN].mean()
                    if positive_rate < 0.05 or positive_rate > 0.95:
                        warnings.append(
                            f"Severe class imbalance: {positive_rate:.1%} positive"
                        )

        val_csv = dp / "val.csv"
        if not val_csv.exists():
            warnings.append("No val.csv found — 20% of training data will be used for validation")
        else:
            try:
                vdf = pd.read_csv(val_csv)
                missing = set(ALL_COLUMNS) - set(vdf.columns)
                if missing:
                    errors.append(f"val.csv missing columns: {sorted(missing)}")
            except Exception as e:
                errors.append(f"Cannot parse val.csv: {e}")

        test_csv = dp / "test.csv"
        if not test_csv.exists():
            warnings.append("No test.csv found — final test evaluation will be skipped")
        else:
            try:
                tdf = pd.read_csv(test_csv)
                missing = set(ALL_COLUMNS) - set(tdf.columns)
                if missing:
                    errors.append(f"test.csv missing columns: {sorted(missing)}")
            except Exception as e:
                errors.append(f"Cannot parse test.csv: {e}")

        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)

    def setup(self, data_path: str, hyperparams: dict) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hyperparams = hyperparams
        dp = Path(data_path)
        batch_size = int(hyperparams.get("batch_size", 64))

        X_seq_train, X_feat_train, y_train, self.feat_mean, self.feat_std, self.seq_mean, self.seq_std = _load_csv(dp / "train.csv")

        self.train_loader = DataLoader(
            TensorDataset(X_seq_train, X_feat_train, y_train),
            batch_size=batch_size,
            shuffle=True,
        )

        val_csv = dp / "val.csv"
        if val_csv.exists():
            X_seq_val, X_feat_val, y_val, _, _, _, _ = _load_csv(
                val_csv, self.feat_mean, self.feat_std, self.seq_mean, self.seq_std
            )
        else:
            n = len(X_seq_train)
            perm = torch.randperm(n)
            split = int(n * 0.8)
            train_idx, val_idx = perm[:split], perm[split:]
            X_seq_val, X_feat_val, y_val = X_seq_train[val_idx], X_feat_train[val_idx], y_train[val_idx]
            X_seq_train, X_feat_train, y_train = X_seq_train[train_idx], X_feat_train[train_idx], y_train[train_idx]
            self.train_loader = DataLoader(
                TensorDataset(X_seq_train, X_feat_train, y_train),
                batch_size=batch_size,
                shuffle=True,
            )

        self.val_loader = DataLoader(
            TensorDataset(X_seq_val, X_feat_val, y_val),
            batch_size=batch_size,
        )

        test_csv = dp / "test.csv"
        if test_csv.exists():
            X_seq_test, X_feat_test, y_test, _, _, _, _ = _load_csv(
                test_csv, self.feat_mean, self.feat_std, self.seq_mean, self.seq_std
            )
            self.test_loader = DataLoader(
                TensorDataset(X_seq_test, X_feat_test, y_test),
                batch_size=batch_size,
            )
        else:
            self.test_loader = None

        lstm_hidden = int(hyperparams.get("lstm_hidden", 64))
        fc_hidden = int(hyperparams.get("fc_hidden", 64))
        dropout_rate = float(hyperparams.get("dropout_rate", 0.2))
        self.model = RetailHybridNet(
            num_features=len(FEATURE_COLUMNS),
            lstm_hidden=lstm_hidden,
            fc_hidden=fc_hidden,
            dropout_rate=dropout_rate,
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=float(hyperparams.get("learning_rate", 0.001)),
        )

        pos_count = (y_train == 1).sum().float()
        neg_count = (y_train == 0).sum().float()
        pos_weight = neg_count / max(pos_count, 1.0)
        self.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, pos_weight]).to(self.device)
        )

    def get_model(self):
        return self.model

    def train(self, model) -> dict:
        model.train()
        epochs = int(self.hyperparams.get("epochs_per_round", 5))
        total_loss, total_correct, total_samples = 0.0, 0, 0

        for _ in range(epochs):
            for seq_batch, feat_batch, y_batch in self.train_loader:
                seq_batch = seq_batch.to(self.device)
                feat_batch = feat_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()
                logits = model(seq_batch, feat_batch)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item() * seq_batch.size(0)
                total_correct += (logits.argmax(1) == y_batch).sum().item()
                total_samples += seq_batch.size(0)

        return {
            "train_loss": total_loss / total_samples,
            "train_accuracy": total_correct / total_samples,
            "num_samples": total_samples,
        }

    def validate(self, model) -> dict:
        return self._evaluate(model, self.val_loader, prefix="")

    def test(self, model) -> dict:
        if self.test_loader is None:
            return {}
        return self._evaluate(model, self.test_loader, prefix="test_")

    def _evaluate(self, model, loader, prefix: str) -> dict:
        model.eval()
        all_labels, all_preds, all_probs = [], [], []
        total_loss, total = 0.0, 0

        with torch.no_grad():
            for seq_batch, feat_batch, y_batch in loader:
                seq_batch = seq_batch.to(self.device)
                feat_batch = feat_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                logits = model(seq_batch, feat_batch)
                loss = self.criterion(logits, y_batch)
                total_loss += loss.item() * seq_batch.size(0)
                total += seq_batch.size(0)

                probs = torch.softmax(logits, dim=1)[:, 1]
                preds = logits.argmax(1)

                all_labels.extend(y_batch.cpu().tolist())
                all_preds.extend(preds.cpu().tolist())
                all_probs.extend(probs.cpu().tolist())

        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            auc = 0.0

        if prefix:
            return {
                f"{prefix}loss": total_loss / total,
                f"{prefix}accuracy": acc,
                f"{prefix}precision": prec,
                f"{prefix}recall": rec,
                f"{prefix}f1_score": f1,
                f"{prefix}auc_roc": auc,
            }
        return {
            "val_loss": total_loss / total,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "auc_roc": auc,
        }