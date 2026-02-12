from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from src.prompt_template import get_anime_prompt


class AnimeRecommender:

    def __init__(self, retriever, api_key: str, model_name: str):

        # Initialize Groq model
        self.llm = ChatGroq(
            api_key=api_key,
            model=model_name,
            temperature=0
        )

        # Your custom prompt template
        self.prompt = get_anime_prompt()

        # Modern LCEL RAG chain
        self.chain = (
            {
                "context": retriever,
                "question": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def get_recommendation(self, query: str):
        return self.chain.invoke(query)
