import streamlit as st
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from rag_pipeline import get_vector_store
from dotenv import load_dotenv

load_dotenv()

st.title("🤖 Chat with My Portfolio (Powered by Groq)")
st.write("Ask anything about my experience, skills, or projects!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("E.g., What languages do you code in?"):
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Initialize the Groq LLM (Llama 3.1 8B is incredibly fast and free on Groq)
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2
    )
    
    # Get our local FAISS database
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    system_prompt = (
        "You are an AI assistant representing the software engineer who built you. "
        "Use the provided context to answer questions about their resume and experience. "
        "If you don't know the answer, politely say that you don't have that information. "
        "Keep answers concise and professional.\n\n"
        "Context: {context}"
    )
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # Generate the response
    with st.chat_message("assistant"):
        response = rag_chain.invoke({"input": prompt})
        answer = response["answer"]
        st.markdown(answer)
    
    st.session_state.messages.append({"role": "assistant", "content": answer})