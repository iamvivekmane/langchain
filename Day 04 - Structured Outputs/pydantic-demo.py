from pydantic import BaseModel,EmailStr,Field
from typing import Optional

class Student(BaseModel):
    # default value
    name : str = 'raj'
    # optional value
    age : Optional[int] = None
    # constraint
    # description works same as annotations in typedDict
    cgpa: float = Field(gt=0,lt=10,default=5,description='A decimal value indicating the CGPA of the student')
    # email validation
    email:EmailStr


# type coercing
new_student ={'age':'77'}

new_student ={'name':'jack'}
new_student ={'age':3}
new_student ={'email':'sss@gmail.com'}
 
student = Student(**new_student)

# convert into dictionary
student_dict = dict(student)
print(student_dict['name'])

# convert into JSON
student_json = student.model_dump_json()
print(student_json)