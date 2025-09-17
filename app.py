import os
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.memory import ConversationBufferMemory

load_dotenv()

app = Flask(__name__)

sec_key = os.getenv('HF_API_KEY')
if not sec_key:
    raise ValueError("Missing HF_API_KEY environment variable")

repo_id = "mistralai/Mistral-7B-Instruct-v0.2"
llm = ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        repo_id=repo_id,
        temperature=0.7,
        huggingfacehub_api_token=sec_key
    )
)

memory = ConversationBufferMemory()

# ... rest 


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_input = request.json.get('message')
    if not user_input:
        return jsonify({'response': 'Please enter a message.'}), 400

    history = memory.load_memory_variables({}).get("history", "")

    messages = [
        SystemMessage(content="You are a helpful assistant."),
    ]

    # Append history and current user message as one big message
    if history:
        messages.append(HumanMessage(content=history))

    messages.append(HumanMessage(content=user_input))

    try:
        response = llm.invoke(messages)
        bot_response = response.content

        memory.save_context({"input": user_input}, {"output": bot_response})

        return jsonify({'response': bot_response})

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[ERROR] {tb}")
        return jsonify({
            'response': f"Error invoking LLM: {str(e)}",
            'traceback': tb
        }), 500



if __name__ == '__main__':
    # Production should NOT use debug=True
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
