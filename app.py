import json
import os
from datetime import datetime
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# ============================================================
# 1. APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="GenAI Chat Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

DEFAULT_MODEL = "openrouter/free"

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a helpful, accurate, and friendly AI assistant. "
    "Explain concepts clearly, ask clarifying questions when necessary, "
    "and admit when you are uncertain."
)

# ============================================================
# 2. SESSION STATE
# ============================================================

def initialize_state():

    if "conversations" not in st.session_state:
        st.session_state.conversations = {
            "chat_1": {
                "title": "New conversation",
                "messages": [],
                "created_at": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "usage": {
                    "prompt": 0,
                    "completion": 0,
                    "total": 0
                }
            }
        }

        st.session_state.active_chat_id = "chat_1"
        st.session_state.chat_counter = 1

    defaults = {
        "system_instruction": DEFAULT_SYSTEM_INSTRUCTION,
        "json_mode": False,
        "temperature": 0.7,
        "max_output_tokens": 2048,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()

# ============================================================
# 3. OPENROUTER API CONFIGURATION
# ============================================================

def get_api_key():

    return (
        os.getenv("OPENROUTER_API_KEY")
        or st.session_state.get("manual_api_key", "").strip()
        or None
    )


def create_openrouter_client(api_key):

    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=60.0,
        max_retries=2,
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Codomax GenAI Chat Assistant"
        }
    )


# ============================================================
# 4. CONVERSATION MANAGEMENT
# ============================================================

def get_active_conversation():

    return st.session_state.conversations[
        st.session_state.active_chat_id
    ]


def create_conversation():

    st.session_state.chat_counter += 1

    chat_id = f"chat_{st.session_state.chat_counter}"

    st.session_state.conversations[chat_id] = {
        "title": "New conversation",
        "messages": [],
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "usage": {
            "prompt": 0,
            "completion": 0,
            "total": 0
        }
    }

    st.session_state.active_chat_id = chat_id


def make_chat_title(first_message):

    cleaned = " ".join(first_message.strip().split())

    return cleaned[:35] + (
        "..." if len(cleaned) > 35 else ""
    )


def build_api_messages(messages):

    api_messages = [
        {
            "role": "system",
            "content": st.session_state.system_instruction
        }
    ]

    for message in messages:

        api_messages.append({
            "role": message["role"],
            "content": message["content"]
        })

    return api_messages


# ============================================================
# 5. API RESPONSE GENERATION
# ============================================================

def generate_ai_response(
    client,
    model_name,
    conversation_messages
):

    api_messages = build_api_messages(
        conversation_messages
    )

    request_args = {
        "model": model_name,
        "messages": api_messages,
        "temperature": st.session_state.temperature,
        "max_tokens": st.session_state.max_output_tokens
    }

    if st.session_state.json_mode:
        request_args["response_format"] = {
            "type": "json_object"
        }

    response = client.chat.completions.create(
        **request_args
    )

    if not response.choices:
        raise RuntimeError(
            "The API returned no response choices."
        )

    answer = response.choices[0].message.content

    if not answer or not answer.strip():
        raise RuntimeError(
            "The AI returned an empty response. Try again."
        )

    usage_data = response.usage

    usage = {
        "prompt": int(
            getattr(usage_data, "prompt_tokens", 0) or 0
        ),
        "completion": int(
            getattr(usage_data, "completion_tokens", 0) or 0
        ),
        "total": int(
            getattr(usage_data, "total_tokens", 0) or 0
        )
    }

    return answer, usage


# ============================================================
# 6. ERROR HANDLING
# ============================================================

def friendly_api_error(error):

    error_text = str(error).lower()

    if "401" in error_text or "unauthorized" in error_text:
        return (
            "API authentication failed. Check your "
            "OpenRouter API key."
        )

    if "402" in error_text or "payment required" in error_text:
        return (
            "The selected model or account may require credits. "
            "Check that you are using an available free model."
        )

    if "403" in error_text or "forbidden" in error_text:
        return (
            "Access denied. Check your API key permissions "
            "and OpenRouter account settings."
        )

    if "429" in error_text or "rate limit" in error_text:
        return (
            "Rate limit reached. Wait a little and try again."
        )

    if "404" in error_text or "not found" in error_text:
        return (
            "Model not found or unavailable. Check the model ID."
        )

    if "timeout" in error_text:
        return (
            "The request timed out. Check your internet "
            "connection and try again."
        )

    if "connection" in error_text:
        return (
            "Connection problem. Check your internet connection."
        )

    return (
        "The OpenRouter request failed. Check your API key, "
        "model availability, internet connection and quota."
    )


# ============================================================
# 7. EXPORT CHAT HISTORY
# ============================================================

def export_conversation(conversation):

    export_data = {
        "application": "GenAI Chat Assistant",
        "module": "Codomax Module 03",
        "provider": "OpenRouter",
        "exported_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "conversation": conversation
    }

    return json.dumps(
        export_data,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🤖 GenAI Assistant")
    st.caption("WLCOME TO THE FUTURE")

    st.divider()

    st.subheader("API Configuration")

    env_key_available = bool(
        os.getenv("OPENROUTER_API_KEY")
    )

    if env_key_available:

        st.success(
            "OpenRouter API key loaded from environment"
        )

    else:

        st.info(
            "Add your API key to .env or enter it below."
        )

        st.text_input(
            "OpenRouter API key",
            type="password",
            key="manual_api_key",
            help="Your API key is kept in this Streamlit session."
        )

    model_name = st.text_input(
        "Model ID",
        value=DEFAULT_MODEL,
        help=(
            "Default: openrouter/free. "
            "You can enter another available model ID."
        )
    ).strip()

    st.caption(
        "Free model availability and rate limits may vary."
    )

    st.divider()

    st.subheader("AI Behaviour")

    st.session_state.system_instruction = st.text_area(
        "Custom system instructions",
        value=st.session_state.system_instruction,
        height=130
    )

    st.session_state.temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=float(st.session_state.temperature),
        step=0.1
    )

    st.session_state.max_output_tokens = st.slider(
        "Maximum output tokens",
        min_value=128,
        max_value=8192,
        value=int(st.session_state.max_output_tokens),
        step=128
    )

    st.session_state.json_mode = st.toggle(
        "JSON response mode",
        value=st.session_state.json_mode
    )

    st.divider()

    st.subheader("Cost Management")

    st.caption(
        "Enter the current model rates if applicable."
    )

    input_rate = st.number_input(
        "Input price (USD / 1M tokens)",
        min_value=0.0,
        value=0.0,
        step=0.01
    )

    output_rate = st.number_input(
        "Output price (USD / 1M tokens)",
        min_value=0.0,
        value=0.0,
        step=0.01
    )

    st.divider()

    st.subheader("Conversation History")

    if st.button(
        "＋ New conversation",
        use_container_width=True
    ):

        create_conversation()
        st.rerun()

    chat_ids = list(
        st.session_state.conversations.keys()
    )

    chat_labels = {
        chat_id: st.session_state.conversations[
            chat_id
        ]["title"]
        for chat_id in chat_ids
    }

    selected_chat = st.selectbox(
        "Select a conversation",
        options=chat_ids,
        index=chat_ids.index(
            st.session_state.active_chat_id
        ),
        format_func=lambda chat_id: chat_labels[chat_id],
        label_visibility="collapsed"
    )

    if selected_chat != st.session_state.active_chat_id:

        st.session_state.active_chat_id = selected_chat
        st.rerun()

    active_conversation = get_active_conversation()

    if active_conversation["messages"]:

        st.download_button(
            "⬇ Export conversation (JSON)",
            data=export_conversation(
                active_conversation
            ),
            file_name="genai_chat_history.json",
            mime="application/json",
            use_container_width=True
        )

    if st.button(
        "🗑 Clear current conversation",
        use_container_width=True
    ):

        active_conversation["messages"] = []
        active_conversation["title"] = "New conversation"

        active_conversation["usage"] = {
            "prompt": 0,
            "completion": 0,
            "total": 0
        }

        st.rerun()

    st.divider()

    st.caption(
        "Chat history is stored in this Streamlit session."
    )


# ============================================================
# 9. MAIN CHAT INTERFACE
# ============================================================

st.title("💬 GenAI Chat Assistant")

st.write(
    "An AI-powered conversational application built "
    "with Python, OpenRouter API and Streamlit."
)

active_conversation = get_active_conversation()

messages = active_conversation["messages"]

usage = active_conversation["usage"]

metric1, metric2, metric3, metric4 = st.columns(4)

estimated_cost = (
    usage["prompt"] * input_rate
    + usage["completion"] * output_rate
) / 1_000_000

metric1.metric(
    "Messages",
    len(messages)
)

metric2.metric(
    "Total tokens",
    f"{usage['total']:,}"
)

metric3.metric(
    "Estimated cost",
    f"${estimated_cost:.6f}"
)

metric4.metric(
    "Model",
    model_name or "Not selected"
)

st.divider()


# ============================================================
# 10. DISPLAY CHAT HISTORY
# ============================================================

for message in messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("json_mode")
        ):

            try:

                parsed_json = json.loads(
                    message["content"]
                )

                with st.expander("View formatted JSON"):
                    st.json(parsed_json)

            except json.JSONDecodeError:
                pass


# ============================================================
# 11. USER INPUT AND API EXECUTION
# ============================================================

user_prompt = st.chat_input(
    "Ask your AI assistant anything..."
)

if user_prompt:

    api_key = get_api_key()

    if not api_key:

        st.error(
            "OpenRouter API key not found. "
            "Add OPENROUTER_API_KEY to your .env file "
            "or enter your key in the sidebar."
        )

        st.stop()

    if not model_name:

        st.error("Enter a valid model ID.")

        st.stop()

    # Save user message
    messages.append({
        "role": "user",
        "content": user_prompt
    })

    if len(messages) == 1:

        active_conversation["title"] = (
            make_chat_title(user_prompt)
        )

    with st.chat_message("user"):

        st.markdown(user_prompt)

    # Generate AI response
    with st.chat_message("assistant"):

        response_placeholder = st.empty()

        try:

            with st.spinner("AI is thinking..."):

                client = create_openrouter_client(
                    api_key
                )

                answer, token_usage = generate_ai_response(
                    client=client,
                    model_name=model_name,
                    conversation_messages=messages
                )

            response_placeholder.markdown(answer)

            # Save successful response
            messages.append({
                "role": "assistant",
                "content": answer,
                "json_mode": st.session_state.json_mode
            })

            # Update token usage
            active_conversation["usage"]["prompt"] += (
                token_usage["prompt"]
            )

            active_conversation["usage"]["completion"] += (
                token_usage["completion"]
            )

            active_conversation["usage"]["total"] += (
                token_usage["total"]
            )

            st.caption(
                f"Tokens this request — "
                f"input: {token_usage['prompt']:,} · "
                f"output: {token_usage['completion']:,} · "
                f"total: {token_usage['total']:,}"
            )

            if st.session_state.json_mode:

                try:

                    parsed_json = json.loads(answer)

                    with st.expander("View formatted JSON"):
                        st.json(parsed_json)

                except json.JSONDecodeError:

                    st.warning(
                        "The response was not valid JSON. "
                        "Try a more specific prompt or "
                        "disable JSON mode."
                    )

        except Exception as error:

            response_placeholder.error(
                friendly_api_error(error)
            )

            with st.expander("Technical error details"):
                st.code(str(error))

            # Remove failed user message
            if messages and messages[-1]["role"] == "user":
                messages.pop()

    st.rerun()


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.caption(
    "FUTURE IS HERE"
    ""
)

st.caption(
    "Token counts are read from API usage metadata when "
    "provided. Estimated cost uses the rates entered in "
    "the sidebar. Verify current model pricing."
)