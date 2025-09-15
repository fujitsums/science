from imports import *
def embed_question(question, keyvault_url, credential,embeding_model,openai_api_version, azure_openai_endpoint):

    secret_client = SecretClient(vault_url=keyvault_url, credential=credential)

    openai_api_key = secret_client.get_secret("AZURE-AI-SERVICES-KEY").value
    
    client = AzureOpenAI(api_version=openai_api_version,
                         api_key=openai_api_key, azure_endpoint=azure_openai_endpoint)
    
    embeded_question = client.embeddings.create(input=question, model=embeding_model)
    return embeded_question

def build_search_filters(folder_filter: str, tags_filter: str) -> str:
    if (folder_filter != "") & (folder_filter != "All"):
        search_filter = f"search.in(folder, '{folder_filter}', ',')"
    else:
        search_filter = None
    if tags_filter != "":
        # quoted_tags_filter = tags_filter.replace(",","','")
        quoted_tags_filter = tags_filter
        if search_filter is not None:
            search_filter = (
                search_filter
                + f" and tags/any(t: search.in(t, '{quoted_tags_filter}', ','))"
            )
        else:
            search_filter = f"tags/any(t: search.in(t, '{quoted_tags_filter}', ','))"
    return search_filter
def index_lookup(question, top, keyvault_url, credential,embeding_model,openai_api_version,azure_openai_endpoint,search_client,filters):
    output = []
    embeddings_raw_response = embed_question(question, keyvault_url, credential,embeding_model,openai_api_version,azure_openai_endpoint)
    embeddings = embeddings_raw_response.data[0].embedding
    
    vector_query = VectorizedQuery(
        vector=embeddings, k_nearest_neighbors=top, fields="contentVector"
    )
    
    results = search_client.search(
        search_text=question,
        select=[
            "title",
            "content",
            "file_name",
            "file_uri",
            "tags",
            "chunk_file",
            "pages",
        ],
        filter=filters,
        vector_queries=[vector_query],
        query_type="semantic",
        semantic_configuration_name="default",
        top=top,
    )
    
    for result in results:
        # result["text"] = result["content"]
        output.append(result)
        # print(output)
    return output
def build_qa_prompt(
    prompt_template: str,
    query_term_language: str,
    follow_up_questions_prompt: str,
    response_length_prompt: str,
    user_persona: str,
    system_persona: str,
) -> str:
    return prompt_template.format(
        query_term_language=query_term_language,
        injected_prompt="",
        follow_up_questions_prompt=follow_up_questions_prompt,
        response_length_prompt=response_length_prompt,
        userPersona=user_persona,
        systemPersona=system_persona,
    )

def generate_follow_up_q(suggest_follow_up_q: bool, follow_up_q_prompt: str) -> str:
    if suggest_follow_up_q:
        return follow_up_q_prompt
    else:
        return ""
def get_response_length_prompt_text(response_length: int) -> str:
    """Function to return the response length prompt text"""
    levels = {
        1024: "succinct",
        2048: "standard",
        3072: "thorough",
    }
    level = levels[response_length]
    return f"Please provide a {level} answer. This means that your answer should be no more than {response_length} tokens long."   
# Aparmar. Custom method to construct Chat History as opposed to single string of chat History.
def get_messages_from_history(
    system_prompt: str,
    model_id: str,
    history: str,
    user_conv: str,
    user_persona: str,
    ai_persona: str,
    few_shots: str,
    max_tokens: int = 4096,
) -> []:
    """
    Construct a list of messages from the chat history and the user's question.
    """
    message_builder = MessageBuilder(system_prompt, model_id)

    try:
        few_shots = json.loads(few_shots.strip().replace("'", '"').replace('\\"', "'"))
    except json.JSONDecodeError:
        print("Error: Invalid JSON")

    # Few Shot prompting. Add examples to show the chat what responses we want. It will try to mimic any responses and make sure they match the rules laid out in the system message.
    for idx, shot in enumerate(few_shots):
        message_builder.append_message(
            role=shot.get("role"), content=shot.get("content"), index=idx + 1
        )

    user_content = user_conv
    append_index = len(few_shots) + 1

    message_builder.append_message(user_persona, user_content, index=append_index)

    for h in history[::-1]:
        if h.get("bot"):
            message_builder.append_message(ai_persona, h.get("bot"), index=append_index)
        message_builder.append_message(user_persona, h.get("user"), index=append_index)
        if message_builder.token_length > max_tokens:
            break

    messages = message_builder.messages
    return messages


# The inputs section will change based on the arguments of the tool function, after you save the code
# Adding type to arguments and return value will help the system show the types properly
# Please update the function name/signature per need

def build_messages(
    system_message: str,
    generated_query: str,
    content: str,
    model_name: str,
    history: List[dict],
    response_prompt_few_shots: List[dict],
    user_persona: str,
    ai_persona: str,
) -> str:
    chatgpt_token_limit = get_token_limit(model_name)
    messages = get_messages_from_history(
        system_message,
        model_name,
        history,
        generated_query
        + " Sources:\n"
        + content
        + "\n\n",  # 3.5 has recency Bias that is why this is here
        user_persona,
        ai_persona,
        response_prompt_few_shots,
        max_tokens=chatgpt_token_limit - 500,
    )
    return messages

def nonewlines(s: str) -> str:
    return s.replace("\n", " ").replace("\r", " ")

# The inputs section will change based on the arguments of the tool function, after you save the code
# Adding type to arguments and return value will help the system show the types properly
# Please update the function name/signature per need
def build_citation_lookup(
    r: List[dict], blob_account_name: str, keyvault_url: str
) -> dict:
    citation_lookup = {}  # dict of "FileX" moniker to the actual file name
    results = []  # list of results to be used in the prompt
    data_points = []  # list of data points to be used in the response

    for idx, doc in enumerate(r):  # for each document in the search results
        # include the "FileX" moniker in the prompt, and the actual file name in the response
        results.append(f"File{idx} " + "| " + nonewlines(doc["content"]))
        data_points.append(
            "/".join(urllib.parse.unquote(doc["file_uri"]).split("/")[4:])
            + "| "
            + nonewlines(doc["file_uri"])
        )

        # add the "FileX" moniker and full file name to the citation lookup
        citation_lookup[f"File{idx}"] = {
            "citation": urllib.parse.unquote(f"/content/{doc['chunk_file']}"),
            "source_path": urllib.parse.unquote(urllib.parse.urlparse(doc["file_uri"]).path),
            "page_number": str(doc["pages"][0]) or "0",
        }

    # create a single string of all the results to be used in the prompt
    results_text = "".join(results)
    if results_text == "":
        content = "\n NONE"
    else:
        content = "\n " + results_text

    return {
        "citation_lookup": citation_lookup,
        "content": content,
        "data_points": data_points,
    } 
def llm_chat_completion(llm_input_msges,credential, openai_api_version, keyvault_url, azure_openai_endpoint,chatGptModelName):
    # Create a secret client using the credential and the KeyVault URL
    secret_client = SecretClient(vault_url=keyvault_url, credential=credential)
    openai_api_key = secret_client.get_secret("AZURE-AI-SERVICES-KEY").value
    client = AzureOpenAI(api_version=openai_api_version,
                         api_key=openai_api_key, azure_endpoint=azure_openai_endpoint)
    llm_reposne = client.chat.completions.create(messages=llm_input_msges, model=chatGptModelName)
    
    return llm_reposne             