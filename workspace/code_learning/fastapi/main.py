from fastapi import FastAPI, Depends, Query, HTTPException
from models import Product
from database import sessionLocal

import database_models
from database import engine
from sqlalchemy.orm import Session 
from sqlalchemy import func

database_models.Base.metadata.create_all(bind=engine)

app = FastAPI() 


products = [
    Product(id = 1, name ="Phone", description = "a smartphone", price = 25000.0, quantity = 10),
    Product(id = 2, name ="Laptop", description = "a high performance laptop", price = 5000.0, quantity = 10),
    Product(id = 3, name ="Pen", description = "a writing pen", price = 50.0, quantity = 10),
    Product(id = 4, name ="Mouse", description = "a mouse", price = 300.0, quantity = 20),
    Product(id = 5, name ="Table", description = "a wooden table", price = 200.0, quantity = 15),    
]

def get_db():
    db = sessionLocal()
    try:
        yield db 
    finally:
        db.close()

def init_db():
    db = sessionLocal()
    count = db.query(database_models.DBProduct).count()
    if count ==0:
        for product in products:
            db.add(database_models.DBProduct(**product.model_dump()))
        db.commit()

init_db()

@app.get("/")
def greet():
    return "Welcome to Telusko Trac"

@app.get("/products")
def get_all_products(db: Session = Depends(get_db)):
    products = db.query(database_models.DBProduct).all()
    return products

@app.get("/product/{id}")
def get_product_by_id(id: int, db: Session=Depends(get_db)):
    product = db.query(database_models.DBProduct).filter(database_models.DBProduct.id == id).first()
    if product:
        return product
    else:
        return {"status_code": 404, "details": "product not found"}

@app.post("/product")
def add_product(product: Product, db: Session=Depends(get_db)):
    db.add(database_models.DBProduct(**product.model_dump()))
    db.commit()
    return product

@app.put("/product")
def update_product(id: int, product: Product, db: Session=Depends(get_db)):
    db_product = db.query(database_models.DBProduct).filter(database_models.DBProduct.id == id).first()
    if db_product:
        db_product.description = product.description
        db.commit()
        return {"message": "product updated"}
    else:
        return {"message": "product not found"}


# ----------------------- #

@app.get("/product")
def search_by_name(
    name: str = Query(default=None, min_length=1, max_length=50, description="Search Product by Name"), 
    sorted_by_price: bool = Query(default=False, description="sort products by price"),
    order: str = Query(default="asc", description="sort order when short by price is true, (asc, desc)"),
    limit: int = Query(default=10, ge=1, le=100, description="Number of items to return"),
    offset: int = Query(default=0, ge=0, description="Pagination offset"),
    db: Session = Depends(get_db)):
    product = db.query(database_models.DBProduct).filter(func.lower(database_models.DBProduct.name) == name.lower()).first()
    if product:
        if sorted_by_price:
            if order.lower() == "asc":
                product = product.order_by(database_models.DBProduct.price.asc)
            else:
                product = product.order_by(database_models.DBProduct.price.desc)
        
        product = product.offset(offset).limit(limit).all()
        
        return product
    else:
        return HTTPException(status_code=404, detail=f"product with name '{name}', not found")
