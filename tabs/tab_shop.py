"""Tab 1: Shopping Agent — conversational LLM agent with tool calling."""

import streamlit as st

from agents.personal import PersonalAgent
from tabs.helpers import render_thinking, render_tool_calls


def render(profiles, shops, customer_name, model, prompt=None):
    profile = profiles[customer_name]
    needs_new = (
        "agent" not in st.session_state
        or st.session_state.get("_cur_customer") != customer_name
        or st.session_state.get("_cur_model") != model
    )
    if needs_new:
        st.session_state.agent = PersonalAgent(profile, shops, model)
        st.session_state._cur_customer = customer_name
        st.session_state._cur_model = model
        st.session_state.messages = []

    agent: PersonalAgent = st.session_state.agent
    messages: list = st.session_state.messages

    for m in messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_thinking(m.get("thinking", []))
                render_tool_calls(m.get("tool_calls", []))

    if prompt:
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Your shopping agent is working…"):
                response = agent.chat(prompt)
            st.markdown(response["content"])
            render_thinking(response.get("thinking", []))
            render_tool_calls(response.get("tool_calls", []))
        messages.append(response)
