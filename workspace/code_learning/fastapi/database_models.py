from sqlalchemy import Column, Integer, Float, String 
from sqlalchemy.ext.declarative import declarative_base 

Base = declarative_base()

class DBProduct(Base):

    __tablename__ = "product"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(50), nullable=False)
    description = Column(String(250))
    price = Column(Float, nullable=False)
    quantity = Column(Integer, nullable=False)

