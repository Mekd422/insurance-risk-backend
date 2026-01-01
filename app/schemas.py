from pydantic import BaseModel

class InsuranceInput(BaseModel):
    VehicleType: str
    RegistrationYear: int
    cubiccapacity: float
    kilowatts: float
    NumberOfDoors: int
    Gender: str
    MaritalStatus: str
    Province: str
    SumInsured: float
