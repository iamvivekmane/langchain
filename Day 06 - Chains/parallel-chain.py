import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables  import RunnableParallel

load_dotenv()

model1 = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

model2 = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

prompt1 = PromptTemplate(
    template= 'Generate short and simple notes from the following text \n {text}',
    inputVariables =['text']
)

prompt2 = PromptTemplate(
    template= 'Generate 5 questions quiz on following text \n {text}',
    inputVariables =['text']
)

prompt3 = PromptTemplate(
    template= 'Merge the provided notes and quiz into a single document notes -> {notes}, quiz ->{quiz}',
    inputVariables =['notes','quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel(
    {
        'notes':prompt1 | model1 | parser,
        'quiz':prompt2 | model2 | parser
    }
)

text = """ 
    # 5 Most Important Points

**1. The bicycle's core design has been essentially unchanged for ~140 years — and it transformed society along the way.**
Karl von Drais's 1817 Draisine evolved through the boneshaker and dangerous penny-farthing until J.K. Starley's 1885 Rover Safety Bicycle established the modern template: equal-sized wheels, rear chain drive, and the diamond frame. Combined with Dunlop's 1888 pneumatic tires, this triggered the 1890s cycling boom — famously credited by Susan B. Anthony with doing "more to emancipate women than anything else in the world."

**2. Bicycles remain the world's most numerous vehicle and the most energy-efficient form of land transport ever devised.**
More than a billion bicycles are in use worldwide — roughly twice the number of cars. Physically, rolling resistance and drivetrain losses dominate at low speeds, but above roughly 25–30 km/h aerodynamic drag becomes the largest force (~70–80% of resistance at racing speeds), which explains why aerodynamics and drafting dominate road racing.

**3. E-bikes are the fastest-growing segment and are reshaping urban mobility.**
Electric-assist bikes became the industry's growth engine from the 2000s onward, driven by battery advances, urban congestion, and aging populations. Standards vary by region: North America classifies them Class 1/2/3 (motor cutoffs at 20–28 mph), while the EU limits pedal-assist motors to 250 W with assistance cutting off at 25 km/h — legally treated as bicycles, not motor vehicles. Cargo e-bikes increasingly substitute for second cars in family logistics.

**4. Cycling delivers major health, environmental, and urban benefits — where infrastructure is built.**
Health-wise it's low-impact, strengthens the heart, improves mental wellbeing, and counts toward the WHO's 150 minutes/week guideline (~400–600 kcal/hour riding). Environmentally, lifecycle emissions are a tiny fraction of a car's, and a bike takes roughly one-tenth the road space and one-twentieth the parking space of a car. The proof is modal leadership: ~25% of all Dutch trips are by bike and nearly half of Copenhagen commutes — outcomes of decades of deliberate investment in protected infrastructure, which is also associated with significantly lower injury rates than mixed-traffic riding.

**5. Safety depends on equipment, behavior, and maintenance — and much of it is preventable.**
Properly fitted helmets meeting standards (CPSC/EN1078) with technologies like MIPS substantially reduce head-injury risk; front white and rear red lights plus reflective clothing dramatically cut nighttime collision risk; riders should ride with traffic, avoid the "door zone" beside parked cars, and maintain predictable lines. Regular mechanical checks — brake function, tire pressure, chain wear (replace at ~0.5% stretch), and bolt tightness — prevent mechanical-failure crashes, a fully avoidable cause of injury.

*If you'd like any of these expanded — e.g., the full history, bike types, buying guidance, or a motorcycle follow-up — let me know.*
"""

# parallel chain

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

result = chain.invoke(text)

print(result)

chain.get_graph().print_ascii()
