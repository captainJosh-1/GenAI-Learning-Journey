from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate , load_prompt

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 200,
        "temperature": 0.7,
        "do_sample": True
    }
)

model = ChatHuggingFace(llm=llm)

st.header('Research Tool')

paper_input = st.selectbox("Select research paper name ",["select....","attention is all you need ","BERT: pre -training of deep bidirectional transformers", "GPT-3 :language models are few-shot learners", "diffusion models beat GANs on image synthesis"])

style_input = st.selectbox("Select explanation style ", ["beginner- friendly ","technical","code-oriented", "mathematical"])

length_input = st.selectbox("Select explaination length", ["short (1-2 paragraphs)","medium(3-5 paragraphs)", "long (detailed explanation)"])


template = load_prompt('template.json')


#fill the placeholders
#removed because of chain
# prompt = template.invoke()

if st.button('Summarize'):
    chain = template | model
    result = chain.invoke({
    'paper_input':paper_input,
    'style_input':style_input,
    'length_input':length_input
})
    #removed because of chain
    # result = model.invoke(prompt)

    st.write(result.content )