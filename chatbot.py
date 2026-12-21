"""

AI Conversational Chatbot Using LangChain + Groq
-------------------------------------------------
A beginner-friendly, terminal-based chatbot that remembers the conversation.

Stack : Python, LangChain, ChatGroq, ChatPromptTemplate,
        MessagesPlaceholder, StrOutputParser
Model : openai/gpt-oss-20b (hosted on Groq)

Setup : pip install -U langchain langchain-groq
Run   : python chatbot.py

"""

import os
from api_key import api_key
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# Configure Groq API key
os.environ["GROQ_API_KEY"] = api_key

# Initialize the language model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2
)

# ---------- 2. Prompt template ----------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly AI assistant. Keep answers short and simple."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

# ---------- 3. Chain (LCEL) and conversation history ----------
chain = prompt | llm | StrOutputParser()

chat_history = []


# ---------- 4. Chat loop ----------
def main():
    print("AI Chatbot ready! Type 'exit' to quit.\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Bot: Goodbye!")
            break
        try:
            answer = chain.invoke(
                {"chat_history": chat_history, "question": question}
            )
        except Exception as error:
            print(f"Bot: Sorry, something went wrong -> {error}")
            continue
        print(f"Bot: {answer}\n")
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))

if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nBot: Goodbye!")
