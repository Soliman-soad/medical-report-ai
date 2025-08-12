import gradio as gr
from utils.upload_file import UploadFile
from utils.chatbot import ChatBot
from utils.ui_settings import UISettings
from medical_agent import run_agent_with_query


with gr.Blocks() as demo:
    with gr.Tabs():
        with gr.TabItem("Q&A-and-RAG-with-SQL-and-TabularData"):
            ##############
            # First ROW:
            ##############
            with gr.Row() as row_one:
                chatbot = gr.Chatbot(
                    [],
                    elem_id="chatbot",
                    bubble_full_width=False,
                    height=500,
                    avatar_images=("images/AI_RT.png", "images/openai.png")
                )
                # **Adding like/dislike icons
                chatbot.like(UISettings.feedback, None, None)
            ##############
            # SECOND ROW:
            ##############
            with gr.Row():
                input_txt = gr.Textbox(
                    lines=4,
                    scale=8,
                    placeholder="Enter text and press enter, or upload CSV files",
                    container=False,
                )
            ##############
            # Third ROW:
            ##############
            with gr.Row() as row_two:
                text_submit_btn = gr.Button(value="Submit text")
                upload_btn = gr.UploadButton(
                    "📁 Upload CSV or XLSX files", file_types=[".csv"], file_count="multiple")
                app_functionality = gr.Dropdown(
                    label="App functionality", choices=["Chat", "Process files"], value="Chat")
                chat_type = gr.Dropdown(
                    label="Chat type", choices=[
                        "Q&A with stored SQL-DB",
                        "Q&A with stored CSV/XLSX SQL-DB",
                        "RAG with stored CSV/XLSX ChromaDB",
                        "Q&A with Uploaded CSV/XLSX SQL-DB",
                        "Medical Agent"
                    ], value="Q&A with stored SQL-DB")
                clear_button = gr.ClearButton([input_txt, chatbot])
            ##############
            # Process:
            ##############
            file_msg = upload_btn.upload(fn=UploadFile.run_pipeline, inputs=[
                upload_btn, chatbot, app_functionality], outputs=[input_txt, chatbot], queue=False)

            def process_input(chatbot, input_txt, chat_type, app_functionality):
                if chat_type == "Medical Agent":
                    try:
                        response = run_agent_with_query(input_txt)
                        chatbot.append((input_txt, response))
                        return "", chatbot
                    except Exception as e:
                        error_message = f"Error: {str(e)}"
                        chatbot.append((input_txt, error_message))
                        return "", chatbot
                else:
                    return ChatBot.respond(chatbot, input_txt, chat_type, app_functionality)

            txt_msg = input_txt.submit(fn=process_input,
                                       inputs=[chatbot, input_txt,
                                               chat_type, app_functionality],
                                       outputs=[input_txt,
                                                chatbot],
                                       queue=False).then(lambda: gr.Textbox(interactive=True),
                                                         None, [input_txt], queue=False)

            txt_msg = text_submit_btn.click(fn=process_input,
                                            inputs=[chatbot, input_txt,
                                                    chat_type, app_functionality],
                                            outputs=[input_txt,
                                                     chatbot],
                                            queue=False).then(lambda: gr.Textbox(interactive=True),
                                                              None, [input_txt], queue=False)


if __name__ == "__main__":
    demo.launch()
