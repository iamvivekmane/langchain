import random

# dummy LLM class
class llm():
    def __init__(self):
        print('LLM created')
    def predict(prompt):
        response_list = [
            'Delhi is capital of india',
            'AI stands for Artificial Intelligence',
            'You are amazing'
        ]
        print(random.choice(response_list))

class promptTemplate():
    def __init__(self,template,input_variables):
        print('Prompt template created')
        self.template= template
        self.input_variables = input_variables 

    def format(self,input_dict):
        return self.template.format(**input_dict)

class llmChain():
    def __init__(self,llm,prompt):
        self.llm = llm
        self.prompt = prompt

    def run(self,input_dict):
        final_prompt = self.prompt.format(input_dict)
        result = self.llm.predict(final_prompt)
        return result










demo = llm()
llm.predict('who am i')

template = promptTemplate(
    template='Explain {topic} in {length}',
    input_variables={'topic','length'}
)
prompt = template.format({'topic':'india','length':'long'})

# llm.predict(prompt)


chain = llmChain(llm,prompt)
chain.run({'topic':'india','length':'long'})