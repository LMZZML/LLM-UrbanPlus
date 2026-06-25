import dataclasses
from enum import auto, Enum
from typing import List, Tuple


class SeparatorStyle(Enum):
    """Different separator style."""
    SINGLE = auto()
    TWO = auto()
    MPT = auto()


def generate_header(message: tuple) -> str:
    ret = ""
    ret += "<|start_header_id|>"
    ret += message[0]
    ret += "<|end_header_id|>"
    ret += "\n\n"
    return ret

def generate_message(message: tuple) -> str:
    ret = generate_header(message)
    ret += message[1].strip()
    ret += "<|eot_id|>"
    return ret

@dataclasses.dataclass
class Conversation:
    """A class that keeps all conversation history."""
    system: str
    roles: tuple
    messages: List[tuple]
    offset: int
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE
    sep: str = "###"
    sep2: str = None
    version: str = "Unknown"

    skip_next: bool = False

    def generate_dialog_prompt(self, dialog: List, is_instruction: bool) -> str:
        ret = ""
        ret += "<|begin_of_text|>"
        # pre-prompt
        ret += generate_message(("system", self.system))
        for message in dialog:
            ret += generate_message(message)
        # Add the start of an assistant message for the model to complete.
        if is_instruction:
            ret += "<|end_of_text|>"
        else:
            ret += generate_header(("assistant", ""))
        return ret

    def get_prompt(self):
        if self.sep_style == SeparatorStyle.SINGLE:
            ret = self.generate_dialog_prompt(self.messages, False)
            return ret
        elif self.sep_style == SeparatorStyle.TWO:
            ret = self.generate_dialog_prompt(self.messages, True)
            return ret
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

    def append_message(self, role, message):
        self.messages.append([role, message])

    def copy(self):
        return Conversation(
            system=self.system,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2)

conv_ourChat_instruction = Conversation(
    system="You are MobileGPT, a large language and urban sensing assistant."
           "You are able to understand the region embedding that the user provides, and assist the user with a variety of tasks using natural language."
           "Follow the instructions carefully and explain your answers in detail.",
    roles=("user", "assistant"),
    version="v1",
    messages=[],
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep="",
    sep2="<|end_of_text|>",
)

conv_ourChat_inference = Conversation(
    system="You are MobileGPT, a large language and urban sensing assistant."
           "You are able to understand the region embedding that the user provides, and assist the user with a variety of tasks using natural language."
           "Follow the instructions carefully and explain your answers in detail.",
    roles=("user", "assistant"),
    version="v1",
    messages=[],
    offset=0,
    sep_style=SeparatorStyle.SINGLE,
    sep="<|end_of_text|>",
)

default_conversation = conv_ourChat_instruction

conv_templates = {
    "conv_ourChat_instruction": conv_ourChat_instruction,
    "conv_ourChat_inference": conv_ourChat_inference
}


if __name__ == "__main__":
    print(default_conversation.get_prompt())
