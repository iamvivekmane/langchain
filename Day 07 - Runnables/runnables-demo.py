import random
from abc import ABC, abstractmethod

# dummy runnable class
class runnable(ABC):
    @abstractmethod
    def invoke(input_data):
        pass
    
# dummy LLM class
class llm(runnable):
    def __init__(self):
        pass
    def invoke(prompt):
        response_list = [
            'Delhi is capital of india',
            'AI stands for Artificial Intelligence',
            'You are amazing'
        ]
        return {'response' : random.choice(response_list)}
    
    def predict(prompt):
        response_list = [
            'Delhi is capital of india',
            'AI stands for Artificial Intelligence',
            'You are amazing'
        ]
        return {'response' : random.choice(response_list)}

# dummy promptTemplate class
class promptTemplate(runnable):
    def __init__(self,template,input_variables):
        self.template = template
        self.input_variables = input_variables 

    def invoke(self,input_dict):
        return self.template.format(**input_dict)
    
    def format(self,input_dict):
        return self.template.format(**input_dict)

# dummy runnableConnector class
class runnableConnector(runnable):
    def __init__(self,runnable_list):
        self.runnable_list = runnable_list

    def invoke(self,input_data):
        for runnable in self.runnable_list:

            input_data = runnable.invoke(input_data)

        return input_data

# dummy strOutputparser class
class strOutputparser(runnable):
    def __init__(self):
        pass
    def invoke(self,input_data):
        return input_data['response']



# used standardized method invoke on llm
demo = llm()
demo.invoke()

template1 = promptTemplate(
    template='Generate a joke on {topic}',
    input_variables={'topic'}
)

template2 = promptTemplate(
    template='Explain the given joke {response}',
    input_variables={'response'}
)

parser = strOutputparser()

chain1 = runnableConnector([template1,llm])

chain2 = runnableConnector([template2,llm,parser])

final_chain = runnableConnector([chain1,chain2])

# used standardized method invoke on chain of chains
print(final_chain.invoke({'topic':'india'}))
