import os
import pandas as pd
import yaml
import logging
from sklearn.model_selection import train_test_split
import shutil
import zipfile
from src.utils import create_logger, BaseUtils


# Logging configuration
logger = create_logger('data_ingestion', 'ingestion_errors.log')

class DataIngestion(BaseUtils):
    def __init__(self, params_path: str, raw_data_dir: str, original_data_dir: str, id_mapping_path: str):
        super().__init__(logger=logger, params_path=params_path)
        self.raw_data_dir = raw_data_dir
        self.original_data_dir = original_data_dir
        self.id_mapping_path = id_mapping_path
        self.params = self.load_params()
        self.df = self.load_all_csvs()
    def fix_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Corrige columnas mal alineadas (si aplica)"""
        try:
            df1 = df.copy()
            cols = df1.columns.tolist()
            # recorremos de atrás hacia adelante
            for i in reversed(range(1, len(cols))):
                df1[cols[i]] = df1[cols[i-1]]

            # la primera columna toma el índice
            df1[cols[0]] = df1.index
            df1.reset_index(drop=True, inplace=True)
            return df1
        except Exception as e:
            self.logger.error(f"Error fixing columns: {e}")
            raise
    def load_all_csvs(self) -> pd.DataFrame:
        """Carga todos los CSV de varios años y los concatena"""
        try:
            all_files = [
                os.path.join(self.original_data_dir, f)
                for f in os.listdir(self.original_data_dir)
                if f.endswith(".csv")
            ]
            dfs = []
            for file in all_files:
                df = pd.read_csv(file, low_memory=False)

                if 'COBERTURA' in df.columns and 'Municipal' not in df['COBERTURA'].values:
                    df = self.fix_columns(df)  # aplica fix solo si no es Municipal
                df = self.map_id_to_name(df)
                df = df.drop_duplicates()
                df['ANIO'] = df['ANIO'].astype(int)
                df = self.drop_columns(df, ['COBERTURA','MES', 'ID_HORA','CONDMUERTO','ID_MINUTO', 'ID_DIA', 'DIASEMANA', 'CONDHERIDO', 'PASAMUERTO',
       'PASAHERIDO', 'PEATMUERTO', 'PEATHERIDO', 'CICLMUERTO', 'CICLHERIDO','AUTOMOVIL', 'CAMPASAJ', 'MICROBUS', 'PASCAMION', 'OMNIBUS', 'TRANVIA',
       'CAMIONETA', 'CAMION', 'TRACTOR', 'FERROCARRI', 'MOTOCICLET','CAPAROD',
       'BICICLETA', 'OTROVEHIC',
       'OTROMUERTO', 'OTROHERIDO', 'NEMUERTO', 'NEHERIDO', 'ESTATUS', 'TIPACCID', 'CAUSAACCI'])
                df = self.clean_invalid_values(df)
                df.rename(columns={'NOM_ENTIDAD': 'Region', 'NOM_MUNICIPIO':'Subregion', 'ANIO':'Year', 
                   'ALIENTO': 'Alcohol','CINTURON': 'Seatbelt', 'ID_EDAD': 'Age',
                     'SEXO': 'Sex', 'URBANA': 'Urban', 'SUBURBANA': 'Suburban'}, inplace=True)
                df = self.adjusting_format(df)

                
                dfs.append(df)
            combined = pd.concat(dfs, ignore_index=True).sort_values(by=['Year'])
            self.logger.debug(f"Loaded and combined {len(all_files)} CSV files")
            return combined
        except Exception as e:
            self.logger.error(f"Error loading CSV files: {e}")
            raise
    def map_id_to_name(self, df1: pd.DataFrame) -> pd.DataFrame:
        """Reemplaza IDs de entidad y municipio con sus nombres"""
        try:
            df_entidad = pd.read_csv(os.path.join(self.id_mapping_path, "tc_entidad.csv"))
            df_municipio = pd.read_csv(os.path.join(self.id_mapping_path, "tc_municipio.csv"))
            df = df1.copy()
            # Crear clave combinada
            df["clave"] = df["ID_ENTIDAD"].astype(str) + "_" + df["ID_MUNICIPIO"].astype(str)
            df_municipio["clave"] = df_municipio["ID_ENTIDAD"].astype(str) + "_" + df_municipio["ID_MUNICIPIO"].astype(str)

            # Mapear municipio
            df["ID_MUNICIPIO"] = df["clave"].map(df_municipio.set_index("clave")["NOM_MUNICIPIO"])

            # Mapear entidad
            df["ID_ENTIDAD"] = df["ID_ENTIDAD"].map(df_entidad.set_index("ID_ENTIDAD")["NOM_ENTIDAD"])

            # Renombrar
            df.rename(columns={
                "ID_ENTIDAD": "NOM_ENTIDAD",
                "ID_MUNICIPIO": "NOM_MUNICIPIO"
            }, inplace=True)

            df.drop(columns=["clave"], inplace=True)
            self.logger.debug("ID to name mapping completed")
            return df
        except Exception as e:
            self.logger.error(f"Error during ID to name mapping: {e}")
            raise
    def clean_invalid_values(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            df1 = df.copy()
            df1 = df1[df1['SEXO'] != 'Se fugó']
            df1= df1[df1['CLASACC'] != 'Certificado cero']
            df1 = df1[(df1['ID_EDAD'] != 99) & (df1['ID_EDAD'] != 0)]
            df1 = df1[df1['NOM_ENTIDAD'] != 'Otros municipios']
            return df1
        except Exception as e:
            self.logger.error(f"Error cleaning invalid values: {e}")
            raise
    def adjusting_format(self, df1: pd.DataFrame) -> pd.DataFrame:
        try:
            df = df1.copy()
            df['Target'] = df['CLASACC'].map({
                'Sólo daños': 'Damaged',
                'No fatal': 'Injured',
                'Fatal': 'Injured'
            })
            df.drop(columns=['CLASACC'], inplace=True)

            df['Urban']= df['Urban'].map({
                'Accidente en intersección': 'Intersection accident',
                'Accidente en no intersección': 'Non-intersection accident',
                'Sin accidente en esta zona': 'No accident in this area'
            })

            df['Suburban']= df['Suburban'].map({'Accidente en carretera estatal': 'State highway accident',
                                                'Accidentes en otro camino': 'Accidents on other road',
                                                'Accidente en camino rural': 'Rural road accident',
                                                'Sin accidente en esta zona': 'No accident in this area'})
            df['Sex']= df['Sex'].map({'Hombre': 'Male', 'Mujer': 'Female'})
            df['Alcohol']= df['Alcohol'].map({
                'No': 'No',
                'Sí': 'Yes',
                'Se ignora': 'Ignored'})
            df['Seatbelt']= df['Seatbelt'].map({
                'No': 'No',
                'Sí': 'Yes',
                'Se ignora': 'Ignored'})
            
            return df

        except Exception as e:
            self.logger.error(f"Error adjusting format: {e}")
            raise
    def drop_columns(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        """Elimina columnas innecesarias"""
        try:
            df_dropped = df.drop(columns=columns, errors='ignore')
            self.logger.debug(f"Dropped columns sucessfully")
            return df_dropped
        except Exception as e:
            self.logger.error(f"Error dropping columns: {e}")
            raise
    def split_data(self) -> dict:
        print(self.df['Year'].unique())
        """Divide el dataset en train, val, test y predict por año"""
        try:
            params = self.params['data_ingestion']
            df = self.df.copy()

            # Asegurar que la columna de año exista
            if "Year" not in df.columns:
                raise KeyError("'Year' column not found in dataframe")

            # Definir cortes temporales
            train = df[(df["Year"] >= params['train_start']) & (df["Year"] < params['train_end'])]
            val = df[(df["Year"] >= params['val_start']) & (df["Year"] < params['val_end'])]
            test = df[(df["Year"] >= params['test_start']) & (df["Year"] < params['test_end'])]

            self.logger.debug(
                f"Data split completed: train={len(train)}, val={len(val)}, test={len(test)}"
            )

            return {
                "train": train,
                "val": val,
                "test": test
            }

        except Exception as e:
            self.logger.error(f"Error during temporal splitting: {e}")
            raise


    def save_data(self, data_splits: dict):
        try:
            os.makedirs(self.raw_data_dir, exist_ok=True)
            for split_name, df_split in data_splits.items():
                file_path = os.path.join(self.raw_data_dir, f"{split_name}.csv")
                df_split.to_csv(file_path, index=False)
                self.logger.debug(f"{split_name} data saved to {file_path}")
        except Exception as e:
            self.logger.error(f"Error saving data splits: {e}")
            raise


# Entrypoint
def main():
    try:
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
        params_path = os.path.join(root_dir, 'params.yaml')
        raw_data_dir = os.path.join(root_dir, 'data/raw')
        original_data_dir = os.path.join(root_dir, 'data/original/conjunto_de_datos')
        id_mapping_path = os.path.join(root_dir, 'data/original/catalogos')

        ingestion = DataIngestion(params_path, raw_data_dir, original_data_dir, id_mapping_path)
        splits = ingestion.split_data()
        ingestion.save_data(splits)

    except Exception as e:
        ingestion.logger.error(f"Failed to complete the data ingestion pipeline: {e}")
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
