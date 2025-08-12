
import os
import pandas as pd
from sqlalchemy import create_engine, inspect

class CreateMedicalDB:
    """
    A class to create a SQLite database from a list of CSV or XLSX files.
    """
    def __init__(self, db_name: str, files: list[str]):
        """
        Initialize an instance of CreateMedicalDB.

        Args:
            db_name (str): The name of the database to be created.
            files (list[str]): A list of paths to the CSV or XLSX files.
        """
        self.db_path = f"sqlite:///data/{db_name}.db"
        self.engine = create_engine(self.db_path)
        self.files = files

    def create_db(self):
        """
        Converts CSV/XLSX files into SQL tables.
        """
        for file_path in self.files:
            file_name, file_extension = os.path.splitext(os.path.basename(file_path))
            if file_extension == ".csv":
                df = pd.read_csv(file_path)
            elif file_extension == ".xlsx":
                df = pd.read_excel(file_path)
            else:
                raise ValueError("The selected file type is not supported")
            df.to_sql(file_name, self.engine, index=False, if_exists='replace')
        print(f"Database {self.db_path} created successfully.")

    def validate_db(self):
        """
        Validates the tables stored in the SQL database.
        """
        insp = inspect(self.engine)
        table_names = insp.get_table_names()
        print("==============================")
        print(f"Available table names in {self.db_path}:", table_names)
        print("==============================")

    def run_pipeline(self):
        """
        Runs the data import pipeline.
        """
        self.create_db()
        self.validate_db()
