import streamlit as st
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from rag_pipeline import get_vector_store
from dotenv import load_dotenv

load_dotenv()

# Page Configuration
st.set_page_config(page_title="Ayush | AI Engineer Portfolio", page_icon="🤖", layout="wide")

# --- SIDEBAR SETUP ---
with st.sidebar:
    st.title("👨‍💻 Ayush's AI Assistant")
    st.write("Software Engineer transitioning to AI Engineering.")
    
    st.markdown("---")
    
    # Download Resume Button
    with open("docs/Ayush_Kashyap_cv.pdf", "rb") as file:
        st.download_button(
            label="📄 Download My Resume (PDF)",
            data=file,
            file_name="Ayush_Resume.pdf",
            mime="application/pdf"
        )
        
    st.markdown("---")
    st.write("🔗 **Connect with me:**")
    st.markdown("[GitHub](https://github.com/Ayush-code-hub) | [LinkedIn](https://linkedin.com)")

# --- MAIN CHAT INTERFACE ---
st.title("🤖 Chat with My Portfolio")
st.write("Ask anything about my experience, skills, or projects!")

# Sample Question Chips
st.write("💡 **Try asking:**")
col1, col2, col3 = st.columns(3)
preset_prompt = None

if col1.button("What are your top technical skills?"):
    preset_prompt = "What are your top technical skills?"
if col2.button("Tell me about your RAG project."):
    preset_prompt = "Tell me about your RAG project."
if col3.button("What is your education background?"):
    preset_prompt = "What is your education background?"

# Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle User Input (either typing or clicking a preset button)
prompt = st.chat_input("E.g., What languages do you code in?") or preset_prompt

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 6})
    
    system_prompt = (
        "You are an AI assistant representing Ayush. "
        "Use the provided context to answer questions accurately. "
        "If you don't know, say you don't have that information.\n\n"
        "Context: {context}"
    )
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    with st.chat_message("assistant"):
        response = rag_chain.invoke({"input": prompt})
        answer = response["answer"]
        st.markdown(answer)
        
        # --- SHOW SOURCES USED ---
        with st.expander("📚 View Document Sources Used"):
            for idx, doc in enumerate(response["context"]):
                st.write(f"**Source {idx+1}:**")
                st.info(doc.page_content)

    st.session_state.messages.append({"role": "assistant", "content": answer})