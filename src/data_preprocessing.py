import os
import logging 
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
import string
import nltk
nltk.download('stopwords')
nltk.download('punkt')

# Ensure the log directory exists
log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

## setting up logger
logger = logging.getLogger('data_preprocessing')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'data_preprocessing.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def transform_text(text):
    """Transforms the input text by converting it to lowercase, tokenizing, removing stopwords and punctuation and stemming."""
    try:
        ps = PorterStemmer()
        # Convert to lowercase
        text = text.lower()
        # Tokenize the text
        text = nltk.word_tokenize(text)
        # Remove stopwords and punctuation
        text = [word for word in text if word not in stopwords.words('english') and word not in string.punctuation]
        # Stem the words
        text = [ps.stem(word) for word in text]
        # Join the tokens back into a single string
        text = ' '.join(text)
        return text
    except Exception as e:
        logger.error('Error during text transformation: %s', e)
        raise

def preprocess_data(data, text_column='text', target_column='target'):
    """Preprocess the DataFrame by encoding the target column, removing duplicates and transforming the text column."""
    try:
        logger.debug('Starting data preprocessing')
        # Encode the target column
        encoder = LabelEncoder()
        data[target_column] = encoder.fit_transform(data[target_column])
        logger.debug('Target column encoded')

        # Remove duplicates row
        data = data.drop_duplicates(keep='first')
        logger.debug('Duplicates removed')

        # apply text transformation to the specified text column
        data.loc[:, text_column] = data[text_column].apply(transform_text)
        logger.debug('Text transformation applied')

        return data
    except KeyError as e:
        logger.error('column not found')
        raise
    except Exception as e:
        logger.error()

def main(text_column='text', target_column='target'):
    """Main function to load raw data, preprocess it and save the processed data."""
    try:
        # fetch the data from data/raw
        train_data = pd.read_csv(r'./data/raw/train.csv')
        test_data = pd.read_csv(r'./data/raw/test.csv')
        logger.debug('Data loaded properly')

        # transform the data
        train_processed_data = preprocess_data(train_data, text_column, target_column)
        test_processed_data = preprocess_data(test_data, text_column, target_column)

        # store the data inside the data/processed 
        data_path = os.path.join("./data", "interim")
        os.makedirs(data_path, exist_ok=True)

        train_processed_data.to_csv(os.path.join(data_path, "train_processed.csv"), index=False)
        test_processed_data.to_csv(os.path.join(data_path, "test_processed.csv"), index=False)
        logger.debug('Processed data saved successfully')
    except Exception as e:
        logger.error('Unexpected error occurred in main function: %s', e)
        raise
        
if __name__ == '__main__':
    main()

