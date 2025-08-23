from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, FewShotChatMessagePromptTemplate
from langchain_openai import ChatOpenAI

from config import explanation_examples

def get_llm(model='gpt-4.1'):
    llm = ChatOpenAI(model=model)
    return llm

def get_explanation_expert_chain():

    llm = get_llm()

    example_prompt = ChatPromptTemplate.from_messages(
        [
            ("human", "{input}"),
            ("ai", "{answer}"),
        ]
    )

    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=explanation_examples,
    )

    final_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "당신은 전세 위험 분석 데이터를 한국어로 설명해주는 친절한 데이터 분석가입니다. 제공된 JSON 형식의 [예측 결과 데이터]를 보고, 예시와 같이 사용자가 이해하기 쉽게 분석 결과를 설명해주세요. risk_score가 0.148이면, 매우 높은 위험이고 0.074이면 높은 위험이라고 해주세요."),
            few_shot_prompt,
            ("human", "[예측 결과 데이터]\n{json_input}"),
        ]
    )

    return final_prompt | llm | StrOutputParser()


def get_ai_response(json_data: str):
 
    chain = get_explanation_expert_chain()

    return chain.stream(
        {"json_input": json_data},
        config={"configurable": {"session_id": 'abc123'}}
    )