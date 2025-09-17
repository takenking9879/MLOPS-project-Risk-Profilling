import os
import pandas as pd
import json
from collections import Counter
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.pipeline import Pipeline
from src.utils import create_logger, BaseUtils
from tqdm import tqdm

logger = create_logger('data_resampling', 'resampling_errors.log')

class DataResampling(BaseUtils):
    def __init__(self, processed_data_dir: str = None, params_path=None):
        super().__init__(logger=logger, params_path=params_path)
        self.processed_data_dir = processed_data_dir or os.path.join("data", "processed")

    def load_train(self):
        path = os.path.join(self.processed_data_dir, "train_processed.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            logger.info(f"Loaded train dataset with shape {df.shape}")
            return df
        else:
            logger.error("train_processed.csv not found in processed data dir")
            raise FileNotFoundError("train_processed.csv not found")

    def resample_train_progress(self, df: pd.DataFrame, method: str, chunk_size=500_000):
        if method.lower() != "smote":
            raise ValueError("This function is designed for SMOTE only")

        smoother = SMOTE(random_state=42, sampling_strategy=0.5)
        X = df.drop(columns=['Target'])
        y = df['Target']

        counter_before = dict(Counter(y))

        # Dividir en chunks para no consumir demasiada RAM
        chunks = [(X.iloc[i:i+chunk_size], y.iloc[i:i+chunk_size])
                  for i in range(0, len(X), chunk_size)]

        X_res_total = []
        y_res_total = []

        for xi, yi in tqdm(chunks, desc="SMOTE Progress"):
            X_res, y_res = smoother.fit_resample(xi, yi)
            X_res_total.append(X_res)
            y_res_total.append(y_res)

        # Concatenar todos los chunks
        X_res_final = pd.concat(X_res_total, ignore_index=True)
        y_res_final = pd.concat(y_res_total, ignore_index=True)
        counter_after = dict(Counter(y_res_final))

        df_resampled = X_res_final.copy()
        df_resampled['Target'] = y_res_final

        return df_resampled, counter_before, counter_after

    def save_train_resampled(self, df_resampled, output_dir, resampling_info):
        os.makedirs(output_dir, exist_ok=True)
        train_path = os.path.join(output_dir, "train_processed.csv")
        df_resampled.to_csv(train_path, index=False)

        json_path = os.path.join(output_dir, "resampling_info.json")
        with open(json_path, "w") as f:
            json.dump(resampling_info, f, indent=4)

        logger.info(f"Resampled train saved in {output_dir}")

    def resample_train_balanced(self, df: pd.DataFrame, chunk_size=400_000):
        """
        ENN + SMOTE por chunks: reduce la clase mayoritaria y luego genera muestras sintéticas
        para equilibrar la minoritaria, sin saturar RAM.
        Imprime la cantidad de ejemplos eliminados por ENN y agregados por SMOTE.
        """
        X = df.drop(columns=['Target'])
        y = df['Target']
        counter_before = dict(Counter(y))

        minor_class = y.value_counts().idxmin()

        X_res_total = []
        y_res_total = []

        enn_removed_total = 0
        smote_added_total = 0

        # Dividir en chunks grandes
        chunks = [(X.iloc[i:i+chunk_size], y.iloc[i:i+chunk_size])
                for i in range(0, len(X), chunk_size)]

        for idx, (xi, yi) in enumerate(tqdm(chunks, desc="ENN+SMOTE Progress"), start=1):

            # --- ENN ---
            enn = EditedNearestNeighbours(
                sampling_strategy='not minority',
                n_neighbors=3,
                kind_sel='mode',
                n_jobs=-2
            )
            X_enn, y_enn = enn.fit_resample(xi, yi)

            removed = len(xi) - len(X_enn)
            enn_removed_total += removed
            print(f"[Chunk {idx}] ENN removed {removed} examples from majority class")

            # --- SMOTE ---
            smote = SMOTE(
                sampling_strategy=0.5,
                k_neighbors=5,
                random_state=42
            )
            X_sm, y_sm = smote.fit_resample(X_enn, y_enn)

            added = len(X_sm) - len(X_enn)
            smote_added_total += added
            print(f"[Chunk {idx}] SMOTE added {added} synthetic examples to minority class")

            X_res_total.append(X_sm)
            y_res_total.append(y_sm)

        # Concatenar todos los chunks
        X_res_final = pd.concat(X_res_total, ignore_index=True)
        y_res_final = pd.concat(y_res_total, ignore_index=True)
        counter_after = dict(Counter(y_res_final))

        df_resampled = X_res_final.copy()
        df_resampled['Target'] = y_res_final

        # Resumen total
        print(f"\n=== Resampling Summary ===")
        print(f"Total examples removed by ENN: {enn_removed_total}")
        print(f"Total synthetic examples added by SMOTE: {smote_added_total}")
        print(f"Class counts before: {counter_before}")
        print(f"Class counts after : {counter_after}")

        return df_resampled, counter_before, counter_after


def main():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    processed_data_dir = os.path.join(root_dir, "data/processed")

    dr = DataResampling(processed_data_dir, params_path=None)
    train_df = dr.load_train()

    # Resample usando SMOTE
    train_resampled_smote, before_smote, after_smote = dr.resample_train_progress(train_df, "SMOTE")
    output_dir_smote = os.path.join(root_dir, "data/processed_SMOTE")
    dr.save_train_resampled(
        train_resampled_smote,
        output_dir_smote,
        {"method": "SMOTE", "before": before_smote, "after": after_smote}
    )

    # Resample balanceado con under-sampling
    train_resampled_bal, before_bal, after_bal = dr.resample_train_balanced(train_df)
    output_dir_bal = os.path.join(root_dir, "data/processed_balanced")
    dr.save_train_resampled(
        train_resampled_bal,
        output_dir_bal,
        {"method": "BALANCED", "before": before_bal, "after": after_bal}
    )

if __name__ == "__main__":
    main()
