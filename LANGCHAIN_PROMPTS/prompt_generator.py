from langchain_core.prompts import PromptTemplate
#template
template = PromptTemplate(
    template="""
please summaries the research paper tittled "{paper_input}"with the following specifications:
explaination style :{style_input}
explaination length :{length_input}
1. mathematical details :
-include relavant mathematical equations if present in the paper.
-explain the mathematical concept using simple , intutive code snippets where appilicable.
2. analogies:
-use relatable analogies to simplify complex ideas.
if certain information is not available in the paper , respond with :"insufficient information available " instead of guessing 
Ensure the summary i sclear ,accurate and aligned with the provided style and length
""",
input_variables=['paper_input','style_input','length_input']
)

template.save('template.json')
