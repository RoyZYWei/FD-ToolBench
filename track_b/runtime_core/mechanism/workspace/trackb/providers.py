"""Offline-tested wire codecs, not claims of a working native model integration.

Session setup, continuation/VAD policy, sockets and playback ACK wiring belong to
provider ports; these pure codecs do not hide response.create/cancellation policy.
"""
import base64
import json


class OpenAIRealtimeCodec:
    def decode(self, message):
        kind = message["type"]
        if kind == "response.function_call_arguments.done":
            arguments = json.loads(message["arguments"])
            if not isinstance(arguments, dict):
                raise ValueError("function arguments must be a JSON object")
            return {"type": "tool.call", "call_id": message["call_id"], "tool": message["name"], "arguments": arguments}
        if kind == "response.output_audio.delta":
            return {"type": "audio.pcm", "pcm": base64.b64decode(message["delta"], validate=True),
                    "utterance_id": f"{message['item_id']}:{message['content_index']}", "sample_rate": 24000}
        if kind == "response.output_audio_transcript.done":
            return {"type": "assistant.transcript", "utterance_id": f"{message['item_id']}:{message['content_index']}", "text": message["transcript"]}
        if kind == "response.output_audio.done":
            return {"type": "audio.generation.done", "utterance_id": f"{message['item_id']}:{message['content_index']}"}
        return {"type": "provider.event", "native_type": kind, "native": message}

    def tool_result(self, result):
        return {"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": result.call_id,
                "output": json.dumps(result.result, ensure_ascii=False, allow_nan=False)}}

    def audio_input(self, pcm, sample_rate=24000):
        if sample_rate != 24000 or len(pcm) % 2:
            raise ValueError("codec requires mono 24 kHz PCM16; resample before sending")
        return {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode("ascii")}

    def truncate(self, receipt):
        item_id, content_index = receipt["utterance_id"].rsplit(":", 1)
        return {"type": "conversation.item.truncate", "item_id": item_id,
                "content_index": int(content_index), "audio_end_ms": int(receipt["audio_end_ms"])}


class GenericToolCodec:
    """Reference JSON tool codec for custom full-duplex agent adapters."""
    def decode(self, message):
        if message["type"] != "tool.call":
            return {"type": "provider.event", "native": message}
        if not isinstance(message.get("arguments"), dict) or not message.get("call_id"):
            raise ValueError("Tool call requires call_id and object arguments")
        return {"type": "tool.call", "call_id": message["call_id"], "tool": message["name"], "arguments": message["arguments"]}

    def tool_result(self, result):
        return {"type": "tool.response", "call_id": result.call_id, "name": result.tool, "result": result.result}
