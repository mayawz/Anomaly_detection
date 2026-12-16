To run the Agent/app/app.py, in terminal:
    ```
    cd my_dir
    uv run streamlit run Agent/app/app.py
    ```
Press Ctrl+C in the terminal to stop it.

To load data into the app:
    Prompt: "Load the CSV at data/network_traffic/df_train.csv"

app.py              run_agent(prompt, client=llm, state=st.session_state, ...)
  └─ agent_loop.py   build_tools(state)                          (line 51)
                     ToolNode(tools)                             (line 96)
       └─ tool_schema.py  each tool's _run(**kwargs)
                          → execute_tool(name, args, state)      (line 95)
            └─ tool_executor.py  if name == "run_pyod_model": run_pyod_model(df, **args) ...
                 └─ tools/tools.py   the actual pandas / PyOD code