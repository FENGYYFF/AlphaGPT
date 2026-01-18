"""
DeepSeek LLM 客户端

用于多 Agent 分析的 LLM 调用
"""
import os
import json
from typing import Optional, Dict, Any, List
from loguru import logger

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("openai 包未安装，LLM 功能将不可用")

from dotenv import load_dotenv
load_dotenv()


class DeepSeekClient:
    """
    DeepSeek API 客户端
    
    使用 OpenAI 兼容接口调用 DeepSeek
    """
    
    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        
        if not self.api_key:
            logger.warning("DEEPSEEK_API_KEY 未配置，LLM 功能将不可用")
            self.client = None
        elif OPENAI_AVAILABLE:
            self.client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        else:
            self.client = None
            
    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 1000,
        json_mode: bool = False
    ) -> Optional[str]:
        """
        发送聊天请求
        
        Args:
            messages: 消息列表 [{"role": "user/assistant/system", "content": "..."}]
            temperature: 温度参数
            max_tokens: 最大 token 数
            json_mode: 是否要求 JSON 输出
            
        Returns:
            LLM 响应文本
        """
        if not self.client:
            logger.error("LLM 客户端未初始化")
            return None
            
        try:
            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            
            response = await self.client.chat.completions.create(**kwargs)
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return None
    
    async def analyze_with_prompt(
        self,
        system_prompt: str,
        user_content: str,
        json_mode: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        使用预设 prompt 进行分析
        
        Args:
            system_prompt: 系统提示词
            user_content: 用户输入内容
            json_mode: 是否解析为 JSON
            
        Returns:
            分析结果字典
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        response = await self.chat(messages, json_mode=json_mode)
        
        if response and json_mode:
            try:
                return json.loads(response)
            except json.JSONDecodeError:
                logger.warning("JSON 解析失败，返回原始文本")
                return {"raw_response": response}
                
        return {"raw_response": response} if response else None


# 全局客户端实例
llm_client = DeepSeekClient()
