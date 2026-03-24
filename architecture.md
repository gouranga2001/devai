```
User Input
   ↓
Normalize Query (rule-based or tiny LLM)
   ↓
Search (FAISS + keyword boost)
   ↓
Return EXACT command from dataset
```

### architecture for writting efficient query optimiser

#### Architecture
Separate concerns into a pipeline
Your current 3-step design is good — extend it into a proper pipeline where each stage is independently testable and swappable:

```
raw input → normalize → classify intent → rewrite → validate → score → output
```

#### Dataset schema suggestation
```
// Current — missing critical fields
{"query": "...", "command": "...", "category": "common", "subject": "kubectl-wait", "source": "tldr"}

// Improved schema
{
  "query": "Wait for a deployment to become available",
  "command": "kubectl wait --for condition=available deployment/{{deployment_name}}",
  
  // NEW: split platform from category
  "platform": ["linux", "macos", "windows", "all"],   // ← enables OS filtering
  "category": "kubernetes",                            // ← more granular than "common"
  
  // NEW: for ranking and display
  "tool": "kubectl",                                   // ← extracted from subject
  "aliases": ["k wait"],                               // ← common shorthand
  "tags": ["kubernetes", "deployment", "wait", "devops"],
  
  // NEW: argument metadata (critical for UX)
  "args": [
    {"placeholder": "deployment_name", "description": "Name of the deployment", "example": "my-app"}
  ],
  
  // NEW: for smarter search
  "description": "Pause until a Kubernetes resource reaches a desired condition",
  "query_variants": [
    "kubectl wait for deployment to be ready",
    "check if k8s deployment is available"
  ],
  
  // NEW: for trust/ranking
  "tldr_version": "en",
  "last_updated": "2024-01",
  "upvotes": 0   // ← you can populate this from usage logs later
}
```

#### The most important additions are:

- platform — without this you'll return Windows dir commands to Linux users
- tool — lets you do "show me all git commands" queries
- args — makes your CLI actually helpful, not just a command printer
- query_variants — massively improves FAISS recall without any model changes