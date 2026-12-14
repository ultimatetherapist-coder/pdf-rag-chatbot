import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"                
)
logging.debug("Debugging information")
logging.info("Embedding model loaded successfully")
logging.warning("Low relevance detected")
logging.error("API request timeout")
logging.critical("Application Failure")