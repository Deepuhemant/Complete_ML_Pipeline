import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging 
import yaml

# Ensure the log drectory exists
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

## logging configuration
logger = logging.getLogger('data_ingestion')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'data_ingestion_log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug("parameters retrieved from %s", params_path)
        return params
    except FileNotFoundError :
        logger.error('file not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading parameters: %s', e)
        raise

        


def load_data(file_path : str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        data = pd.read_csv(file_path)
        logger.debug('Data loaded from %s', file_path)
        return data
    except pd.errors.ParserError as e:
        logger.error('Failed to parse CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occured whilw loading the data: %s', e)
        raise

def preprocess_data(data : pd.DataFrame) -> pd.DataFrame :
    """Preprocess the data"""
    try:
        data.drop(columns = ['Unnamed: 2','Unnamed: 3','Unnamed: 4'], inplace=True)
        data.rename(columns = {'v1' : 'target', 'v2':'text'}, inplace=True)
        logger.debug('Data preprocessing completed')
        return data
    except KeyError as e:
        logger.error('Missing column in the dataframe: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error during preprocessing: %s', e)
        raise

def save_data(train_data : pd.DataFrame, test_data : pd.DataFrame, data_path: str) -> None:
    """save the train and test datasets"""
    try:
        raw_data_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path, "train.csv"), index=False)
        test_data.to_csv(os.path.join(raw_data_path, "test.csv"), index=False)
        logger.debug('Train and Test data saved to %s', raw_data_path)
    except Exception as e:
        logger.error('Unexpected error occurred while saving the data: %s', e)
        raise

def main():
    try:
        test_size = 0.3
        data_path = "experiment\spam.csv"
        data = load_data(file_path = data_path)
        final_data = preprocess_data(data)
        train_data, test_data = train_test_split(final_data, test_size=test_size, random_state=42)
        save_data(train_data, test_data, data_path = "./data")
    except Exception as e:
        logger.error('Failed to complete the data ingestion process: %s', e)
        print(f"Error: {e}")


if __name__ == '__main__':
    main()
  


 

