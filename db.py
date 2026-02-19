# db.py - small SQLite helper using SQLAlchemy for convenience
from sqlalchemy import create_engine, Table, Column, Integer, String, Float, MetaData, DateTime, Text
from sqlalchemy.exc import SQLAlchemyError
import pandas as pd

def get_engine(path):
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    return engine

def df_to_table(df: pd.DataFrame, engine, table_name: str, if_exists='append'):
    df.to_sql(table_name, engine, if_exists=if_exists, index=False)

def read_table(engine, table_name: str):
    try:
        return pd.read_sql_table(table_name, engine)
    except Exception:
        return None
