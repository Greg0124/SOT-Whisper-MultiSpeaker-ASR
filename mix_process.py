import re
import torch

def normalize_text(text):
    # 移除特殊標記，例如 <|startoftranscript|> 和 <|notimestamps|>
    text = re.sub(r'<\|startoftranscript\|>|<\|notimestamps\|>|<\|endoftext\|>|<\|en\|>|<\|transcribe\|>', '', text)
    # 將文本轉為小寫並拆分成單詞
    words = text.lower().split()
    return words

def convert_texts_to_word_lists(texts):
    return [normalize_text(text) for text in texts]


def swap_before_after_special_token(words, special_token="<|cc|>"):
    """Swap the words before and after the special token, keeping the token in the middle."""
    if special_token not in words:
        return words, False, words, words
    # Find the index of the special token
    token_index = words.index(special_token)
    
    # Split the list into before and after the special token
    before_token = words[:token_index]
    after_token = words[token_index+1:]
    
    if before_token == after_token:
        error = True
    else:
        error = False
    
    # Swap the two parts and insert the special token back in the middle
    swapped_words = after_token + [special_token] + before_token
    
    return swapped_words, error, before_token, after_token

def mix_audio_fixed_delay(sig1, sig2, delay, sample_rate=16000):
    """
    Mix sig1 and sig2 with a delay applied to sig2.
    
    Args:
        sig1 (torch.Tensor): The first audio signal (1D or 2D tensor).
        sig2 (torch.Tensor): The second audio signal (1D or 2D tensor).
        delay (float): The delay applied to sig2 in seconds.
        sample_rate (int): The sample rate of the audio signals (default: 16000).
        
    Returns:
        torch.Tensor: The mixed audio signal.
    """
    # Ensure sig1 and sig2 are tensors and in the correct shape
    if not isinstance(sig1, torch.Tensor) or not isinstance(sig2, torch.Tensor):
        raise ValueError("Both sig1 and sig2 must be torch.Tensor instances.")
    if len(sig1.shape) > 1 or len(sig2.shape) > 1:
        raise ValueError("sig1 and sig2 must be 1D audio signals.")

    # Calculate the delay in samples
    delay_samples = int(delay * sample_rate)
    
    # Add zero-padding to sig2 to apply the delay
    padding = torch.zeros(delay_samples, dtype=sig2.dtype, device=sig2.device)
    sig2_delayed = torch.cat([padding, sig2])
    
    # Adjust lengths to be equal
    max_len = max(len(sig1), len(sig2_delayed))
    sig1 = torch.cat([sig1, torch.zeros(max_len - len(sig1), dtype=sig1.dtype, device=sig1.device)])
    sig2_delayed = torch.cat([sig2_delayed, torch.zeros(max_len - len(sig2_delayed), dtype=sig2.dtype, device=sig2.device)])
    
    # Mix the signals
    mixed_signal = sig1 + sig2_delayed
    
    return mixed_signal

def de1_st2(input_list):
    cc_count = 0
    output_list = []

    for item in input_list:
        if item == '<|cc|>':
            cc_count += 1
        # 如果 <|cc|> 出現次數大於 2，停止添加元素
        if cc_count > 1:
            return output_list
        output_list.append(item)
    return input_list



# from difflib import SequenceMatcher

# def align_tokens(tokens1, tokens2):
#     """
#     將兩個 Token 序列進行對齊。
#     """
#     # 初始化 SequenceMatcher
#     matcher = SequenceMatcher(None, tokens1[:-1], tokens2)

#     operations = {"equal": [], "replace": [], "delete": [], "insert": []}  # 記錄操作索引範圍

#     # 獲取操作步驟
#     for tag, i1, i2, j1, j2 in matcher.get_opcodes():
#         operations[tag].append(((i1, i2), (j1, j2)))
#     print(operations)    
#     try:
#         tokens1 = tokens1[:operations['replace'][-1][-2][-2]]
#         tokens2 = tokens2[operations['replace'][-1][-1][-2]:]
#     except:
#         print(operations)
#     tokens = tokens1 + [220] + tokens2
#     return tokens

