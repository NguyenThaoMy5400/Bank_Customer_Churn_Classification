from pydantic import BaseModel

class CustomerData(BaseModel):
    Geography: str
    Gender: str
    HasCrCard: int
    IsActiveMember: int
    CreditScore: float
    Age: float
    Tenure: float
    Balance: float
    NumOfProducts: int
    EstimatedSalary: float

