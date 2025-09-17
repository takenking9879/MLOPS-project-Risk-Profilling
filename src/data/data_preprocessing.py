import os
import pandas as pd
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import KNNImputer, SimpleImputer
import yaml
import joblib
from src.utils import create_logger, BaseUtils
from category_encoders import TargetEncoder
import numpy as np

# Logging configuration

logger = create_logger('data_preprocessing', 'preprocessing_errors.log')

class DataPreprocessing(BaseUtils):
    def __init__(self, params_path: str, raw_data_dir: str, preprocessed_data_dir: str = None):
        super().__init__(logger=logger,params_path=params_path)
        self.raw_data_dir = raw_data_dir
        self.preprocessed_data_dir = preprocessed_data_dir or os.path.join("data", "processed")
        self.params = self.load_params()
        self.scaler = self._choose_scaler()
        self.imputer = self._choose_imputer()
        self.encoder_region = TargetEncoder()
        self.encoder_subregion = TargetEncoder()
        self.map_ratios = {}
        self.columns = None

    def apply_ratios_from_train(self, splits: dict) -> dict:
        """Calcula ratios con train y los aplica a val/test."""
        train = splits["train"].copy()
        val = splits["val"].copy()
        test = splits["test"].copy()

        # Calcular solo con train
        cols_target_map = {"Seatbelt": ["Ignored", "Yes"], "Alcohol": ["Ignored", "Yes"]}
        for col, values in cols_target_map.items():
            for v in values:
                self.map_ratios[f"subregion_{col.lower()}_{v.lower()}"] = (
                    train.Subregion[train[col] == v].value_counts() /
                    train.Subregion.value_counts()
                ).fillna(0)

                self.map_ratios[f"age_{col.lower()}_{v.lower()}"] = (
                    train.Age[train[col] == v].value_counts() /
                    train.Age.value_counts()
                ).fillna(0)

        # Función para asignar
        def map_ratios(df):
            df = df.copy()
            for feat, mapping in self.map_ratios.items():
                if feat.startswith("subregion"):
                    df[feat] = df["Subregion"].map(mapping).fillna(0)
                else:
                    df[feat] = df["Age"].map(mapping).fillna(0)
            return df

        return {
            "train": map_ratios(train),
            "val": map_ratios(val),
            "test": map_ratios(test),
        }

    def encoding_region_subregion(self, df: pd.DataFrame, fit: bool = True) -> dict:
        """Transforma Region y Subregion a categorías numéricas sin data leakage"""
        try:
            # Fit solo en train
            df = df.copy()
            if fit:
                self.encoder_region.fit(df[['Region']], df['Target'])
                self.encoder_subregion.fit(df[['Subregion']], df['Target'])
                self.logger.debug("TargetEncoder fitted")

            df['region_encoded'] = self.encoder_region.transform(df[['Region']])
            df['subregion_encoded'] = self.encoder_subregion.transform(df[['Subregion']])
            self.logger.debug("Region and Subregion encoded with transform")
            df.drop(columns=['Region', 'Subregion'], inplace=True)
            return df
        except Exception as e:
            self.logger.error(f"Error transforming Region and Subregion: {e}")
            raise

    def _choose_scaler(self):
            try:
                scalers = {
                    "standardscaler": StandardScaler,
                    "minmaxscaler": MinMaxScaler,
                    "robustscaler": RobustScaler
                }
                scaler_type = self.params['data_preprocessing']['scaler_method'].lower()
                if scaler_type not in scalers:
                    raise ValueError(f"Unknown scaler_method '{scaler_type}' in params.yaml")
                
                scaler = scalers[scaler_type]()
                self.logger.debug(f"Scaler chosen: {scaler.__class__.__name__}")
                return scaler
            except Exception as e:
                self.logger.error(f"Error choosing scaler: {e}")
                raise

    def _choose_imputer(self):
        try:
            imputers = {
                "knnimputer": KNNImputer,
                "simpleimputer": lambda: SimpleImputer(strategy='mean')
            }
            imputer_type = self.params['data_preprocessing']['imputer_method'].lower()
            if imputer_type not in imputers:
                raise ValueError(f"Unknown imputer_method '{imputer_type}' in params.yaml")
            
            imputer = imputers[imputer_type]()
            self.logger.debug(f"Imputer chosen: {imputer.__class__.__name__}")
            return imputer
        except Exception as e:
            self.logger.error(f"Error choosing imputer: {e}")
            raise

    def load_data(self, filenames: list[str]) -> dict[str, pd.DataFrame]:
        datasets = {}
        for file in filenames:
            path = os.path.join(self.raw_data_dir, file)
            try:
                df = pd.read_csv(path)
                if 'id' in df.columns:
                    df = df.drop(columns='id')
                datasets[file.split('.')[0]] = df
                self.logger.debug(f"Loaded {file} with shape {df.shape}")
            except Exception as e:
                self.logger.error(f"Error loading {file}: {e}")
                raise
        return datasets

    def fit_imputer(self, df: pd.DataFrame) -> None:
        """
        Fit the imputer using the provided DataFrame (without the target column)
        and logs the operation.
        """
        try:
            data = df.drop(columns=['Target'], errors='ignore')
            self.imputer.fit(data)
            self.logger.debug("Imputer fitted with training data")
        except Exception as e:
            self.logger.error(f"Error fitting imputer: {e}")
            raise

    def normalize(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        try:
            df = df.copy()
            target = df['Target']          # <-- guardamos Class en target
            df = df.drop(columns=['Target'])
            df['Age_log1p'] = np.log1p(df['Age'])
            cols_to_scale = ['Age', 'Age_log1p']
            self.columns = df.columns     # <-- guardamos las columnas originales
            if fit:
                self.fit_imputer(df)
                df[cols_to_scale] = self.scaler.fit_transform(df[cols_to_scale])
                self.logger.debug("Data normalized with fit_transform")
            else:
                df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])
                self.logger.debug("Data normalized with transform")
            df['Target'] = target
            return df
        except Exception as e:
            self.logger.error(f"Error normalizing data: {e}")
            raise


    def save_datasets(self, datasets: dict[str, pd.DataFrame]) -> None:
        try:
            os.makedirs(self.preprocessed_data_dir, exist_ok=True)
            for name, df in datasets.items():
                file_path = os.path.join(self.preprocessed_data_dir, f"{name}_processed.csv")
                df.to_csv(file_path, index=False)
                self.logger.debug(f"Saved {name} to {file_path}")
        except Exception as e:
            self.logger.error(f"Error saving datasets: {e}")
            raise

    def save_scaler(self, filename: str = "scaler_age_log1p.pkl") -> None:
        try:
            artifacts_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')), "artifacts")
            os.makedirs(artifacts_dir, exist_ok=True)
            save_path = os.path.join(artifacts_dir, filename)
            
            # Guardar scaler + columnas originales
            joblib.dump({
                'scaler': self.scaler,
                'columns': ['Age', 'Age_log1p']
            }, save_path)
            
            self.logger.debug(f"Scaler guardado en {save_path}")
        except Exception as e:
            self.logger.error(f"No se pudo guardar el scaler: {e}")
            raise

    def save_imputer(self, filename: str = "imputer.pkl") -> None:
        try:
            artifacts_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')), "artifacts")
            os.makedirs(artifacts_dir, exist_ok=True)
            save_path = os.path.join(artifacts_dir, filename)
            
            # Guardar imputer + columnas originales
            joblib.dump({
                'imputer': self.imputer,
                'columns': self.columns  # Usar las mismas columnas del fit
            }, save_path)
            
            self.logger.debug(f"imputer guardado en {save_path}")
        except Exception as e:
            self.logger.error(f"No se pudo guardar el imputer: {e}")
            raise

    def save_region_subregion_encoders(self, filenames: list = ['encoder_region.pkl', 'encoder_subregion.pkl']) -> None:
        try:
            artifacts_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')), "artifacts")
            os.makedirs(artifacts_dir, exist_ok=True)
            save_path_region = os.path.join(artifacts_dir, filenames[0])
            save_path_subregion = os.path.join(artifacts_dir, filenames[1])
            
            # Guardar imputer + columnas originales
            joblib.dump({
                'encoder_region': self.encoder_region,
                'columns': self.columns  # Usar las mismas columnas del fit
            }, save_path_region)

            joblib.dump({
                'encoder_subregion': self.encoder_subregion,
                'columns': self.columns  # Usar las mismas columnas del fit
            }, save_path_subregion)
            
            self.logger.debug(f"encoder_region guardado en {save_path_region}")
            self.logger.debug(f"encoder_subregion guardado en {save_path_subregion}")
        except Exception as e:
            self.logger.error(f"No se pudo guardar el imputer: {e}")
            raise

    def save_ratios(self, filename: str = "map_ratios_train.pkl") -> None:
        try:
            artifacts_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')), "artifacts")
            os.makedirs(artifacts_dir, exist_ok=True)
            save_path = os.path.join(artifacts_dir, filename)
            
            joblib.dump(self.map_ratios, save_path)
            self.logger.debug(f"map_ratios guardado en {save_path}")
        except Exception as e:
            self.logger.error(f"No se pudo guardar map_ratios: {e}")
            raise

# Entrypoint
def main():
    try:
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
        params_path = os.path.join(root_dir, 'params.yaml')
        raw_data_dir = os.path.join(root_dir, 'data/raw')
        processed_data_dir = os.path.join(root_dir, 'data/processed')

        dp = DataPreprocessing(params_path, raw_data_dir, processed_data_dir)

        # Cargar datasets
        filenames = ["train.csv", "val.csv", "test.csv"]
        datasets = dp.load_data(filenames)


        # Apply ratios
        datasets = dp.apply_ratios_from_train(datasets)

        for name, df in datasets.items():
            fit = (name == "train")
            # Apply One-Hot-Encoding
            df_temp = pd.get_dummies(df, columns=['Urban', 'Suburban', 'Sex', 'Alcohol', 'Seatbelt'],
                                             prefix=['Urban', 'Suburban', 'Sex', 'Alcohol', 'Seatbelt'], dtype=int)
            # Encoding categorical variables Region and Subregion (it drops Region and Subregion)
            df_temp = dp.encoding_region_subregion(df_temp, fit=fit)
            # Target Damaged = 0 vs Injured = 1
            df_temp['Target'] = df_temp['Target'].map({'Damaged': 0, 'Injured': 1})
            df_temp = df_temp.drop(columns=['Year'], errors='ignore')  # <-- eliminar Year si existe
            # Normalizar Age y añadir Age_log1p
            datasets[name] = dp.normalize(df_temp, fit=fit)

        # Guardar datasets procesados
        dp.save_datasets(datasets)

        # Guardar Targetencoders
        dp.save_region_subregion_encoders()

        # Guardar ratios del feature engineering
        dp.save_ratios()

        # Guardar scaler
        dp.save_scaler()

        # Guardar imputer
        dp.save_imputer()

    except Exception as e:
        dp.logger.error(f"Failed to complete the data preprocessing pipeline: {e}")
        print(f"Error: {e}")


if __name__ == "__main__":
    main()