from src.vector_store import VectorStoreBuilder 
from src.recommender import AnimeRecommender 
from config.config import GROQ_API_KEY, MODEL_NAME 
from utils.logger import get_logger
from utils.custom_exception import CustomException 


logger = get_logger(__name__)

class AnimeRecommendationPipeline: 
    def __init__(self,persist_dir="chroma_db"):
        try:
            logger.info("Intilizing Recommandation Pipeline") 

            vector_builder = VectorStoreBuilder(csv_path = "", persist_dir=persist_dir)

            retriver = vector_builder.load_vector_store().as_retriever() 


            self.recommender = AnimeRecommender(retriver,GROQ_API_KEY,MODEL_NAME)

            logger.info("Piple intialized sucessfully...")
        
        except Exception as e: 
            logger.error(f"Faile to initizale pipeline{str(e)}")
            raise CustomException("Error during pipeline intializations",e)
        

    def recommend(self,query:str) -> str: 
        try: 
            logger.info(f"Recived a query{query}")

            recommendation = self.recommender.get_recommendation(query)

            logger.info("Recommendation generated sucesfully..")

            return recommendation 
        
        except Exception as e: 
            logger.error(f"failed to get recommendation{str(e)}")
            raise CustomException("Error during pipeline intialization",e)
