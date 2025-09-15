from azure.keyvault.secrets import SecretClient
from openai import AzureOpenAI
from azure.search.documents.models import VectorizedQuery
import pandas as pd
from core.messagebuilder import MessageBuilder
from core.modelhelper import get_token_limit
from core.modelhelper import num_tokens_from_messages
from typing import List, Sequence
import json
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.identity import DefaultAzureCredential
import urllib.parse