from typing import TypedDict

class person(TypedDict):
    name : str
    age : int

new_person : person = {'name':'jon','age':99}


print(new_person)
