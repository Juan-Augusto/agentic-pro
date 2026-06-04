from dotenv import load_dotenv
import os
import requests
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

load_dotenv()

game_name = "sonsoftheforest"
wiki_url = f"https://{game_name}.wiki.gg/api.php?action=query&format=json&prop=revisions&titles=Enemies&rvprop=timestamp|user|comment|content&rvslots=main" 

def curl_wiki():
    response = requests.get(wiki_url)
    return response.text

def main():
    wiki_response = curl_wiki()
    summary_template = "given the information returned from curl {wiki_response} about the topic {game_name} create:" \
    "1. Short summary" \
    "2. Two interesting facts about what was returned"

    summary_prompt_template = PromptTemplate(
        input_variables=["wiki_url", "game_name"], template=summary_template
    )

    llm = ChatOllama(temperature=0, model="gemma3:4b")

    chain = summary_prompt_template | llm
    response = chain.invoke(input={"wiki_response": wiki_response, "game_name": game_name})
    print(response) 

if __name__ == "__main__":
    main()
