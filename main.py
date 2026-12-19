from dotenv import load_dotenv

load_dotenv()

from graph.graph import app


if __name__ == "__main__":
    print("Hello from advance RAG")
    output = app.invoke(input={"question": "what is agent memory?"})
    print(output["generation"])
