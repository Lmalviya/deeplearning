from pydantic import BaseModel, model_validator, field_validator, computed_field, AnyUrl

class Product(BaseModel):
    id: int
    name: str
    description: str
    price: float
    quantity: int 

    @field_validator("description", mode="after")
    @classmethod
    def description_len_validator(cls, value: str):
        if len(value) == 0:
            raise ValueError("Description should be more then 0 length")
        return value

    @model_validator(mode="after")
    @classmethod
    def validate_business_rules(cls, model: "Product"):
        if model.price == 0.0 and model.quantity > 0:
            raise ValueError("Price can not be zero")

        return model



