from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import gradio as gr

print("Loading model...")

tokenizer = AutoTokenizer.from_pretrained("./rcoem-chatbot-final")

model = AutoModelForCausalLM.from_pretrained(
    "./rcoem-chatbot-final"
)

chatbot = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100
)

def respond(question):
    result = chatbot(
        f"### Question: {question}\n### Answer:"
    )

    answer = result[0]["generated_text"].split("### Answer:")[-1].strip()

    return answer

gr.Interface(
    fn=respond,
    inputs=gr.Textbox(label="Ask RCOEM ChatBot"),
    outputs=gr.Textbox(label="Answer"),
    title="RCOEM ChatBot",
    description="Fine-tuned chatbot for RCOEM queries"
).launch()