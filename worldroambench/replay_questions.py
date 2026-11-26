"""Concurrent replay matched by per-frame questions."""
from types import SimpleNamespace
from threading import Lock
from .vlm import ReplayMismatch

class QuestionReplayClient:
    mode='replay'
    def __init__(self,records,model='qwen3-vl-plus'):
        self.model=model;self.remaining={}
        for r in records:self.remaining.setdefault(r['question'],[]).append(r['response'])
        self.lock=Lock();self.chat=SimpleNamespace(completions=self)
    def create(self,**request):
        if request.get('model')!=self.model:raise ReplayMismatch('Model mismatch')
        texts=[]
        for m in request['messages']:
            c=m.get('content',[])
            if isinstance(c,str):texts.append(c)
            else:texts.extend(x['text'] for x in c if x.get('type')=='text')
        normalized=list(texts)
        for text in texts:
            marker='Question: '
            suffix='\n\nAfter your reasoning, conclude'
            if marker in text and suffix in text:
                normalized.append(text.split(marker,1)[1].rsplit(suffix,1)[0])
        texts=normalized
        with self.lock:
            candidates=[q for q,values in self.remaining.items() if values and any(q==t or t.endswith(q) for t in texts)]
            if len(candidates)!=1:raise ReplayMismatch('Unmatched or ambiguous replay question')
            content=self.remaining[candidates[0]].pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    def assert_consumed(self):
        if any(self.remaining.values()):raise ReplayMismatch('Unused optical replay responses')
