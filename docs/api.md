# API reference

The web page is a client of this API, and any other client can use it the same way. Photos are
sent as the raw request body (JPEG, PNG or HEIC, up to 32 MB and 100 megapixels), never as
multipart form data, so they stay in memory. Every reply is JSON except `GET /`.

## Sessions

A session holds one person's three references in server memory. Start one with `POST
/api/reset`; it returns a token to send in the `X-Session` header of every later call. A
session ends when the same client starts over, after 15 minutes without a call, when the server
is full (100 sessions) and it is the least recently used and idle for over 2 minutes, or when
the server restarts. Nothing is kept after it ends. When the server is full and no session is
that idle, `POST /api/reset` answers 503 with "The server is full. Try again in a few minutes."

`POST /api/reset` requires an `X-Session` header with any value (the current token, or `new`).
A web page on another site cannot send that header without a CORS preflight, which this server
never grants.

## Calls

### `POST /api/reset`

Ends the session named in `X-Session`, if any, and starts a new one.

```json
{"ok": true, "token": "Wb0x6Y7...Q"}
```

### `POST /api/reference/{slot}`

`slot` is 1, 2 or 3. Body: the photo. The reply describes all three slots, so a client can draw
them from it.

```json
{
  "ok": true,
  "slot": 2,
  "slots": ["data:image/png;base64,...", "data:image/png;base64,...", null],
  "ready": false,
  "message": "",
  "retake": []
}
```

When the photo cannot be used, the slot is emptied and the reply says why, with the cleaned
image when there is one:

```json
{"ok": false, "slot": 2, "problem": "Reference 2 is blurry. Hold the phone still and retake it.", "crop": "data:image/png;base64,...", "slots": ["...", null, null], "ready": false, "message": "", "retake": []}
```

Once all three slots are filled, `message` says whether they agree and `retake` lists the slots
to photograph again, and `kind` names the problem: `"The references are good."` with
`ready: true`; `outlier`, one reference that does not match the other two; `copy`, two
references more alike than two different signings of one writer were in calibration (likely one
signing photographed twice); or `all`, no two that match.

### `POST /api/check`

Body: the photo of the signature to check. Requires three references that agree.

```json
{
  "ok": true,
  "verdict": "same",
  "message": "Same signature",
  "crop": "data:image/png;base64,...",
  "references": ["data:image/png;base64,...", "...", "..."]
}
```

`verdict` is `same`, `different` or `not_sure`; `references` are the cleaned references the
verdict used. When the photo cannot be used: `{"ok": false, "problem": "...", "crop": ...}`.
Without three matching references: `{"ok": false, "message": "Add three matching references
first.", "status": {...}}`, where `status` holds the session's slots, `ready`, `message`,
`retake` and `kind` as in a reference reply.

### `GET /healthz`

`{"ok": true}` once the model is loaded. For container health checks and load balancers.

## Photo problems

| Problem | Message (for Reference 1) |
|---|---|
| Not an image, a damaged file, or another format | Reference 1 is not a photo I can read. Take it again. |
| Over 32 MB or 100 megapixels | Reference 1 is too large. Take it again at a lower resolution. |
| No ink found | Reference 1 shows no signature. Photograph the signature on blank paper. |
| Ink touches the edge of the photo | Reference 1 has ink touching its border. Keep the whole signature inside the frame and only paper around it. |
| The photo shows the sheet's edge | Reference 1 shows the edge of the paper. Move closer so that only paper shows around the signature. |
| Signature too small | Reference 1 shows the signature too small. Move closer so it fills the frame. |
| Blurry | Reference 1 is blurry. Hold the phone still and retake it. |
| Ink too faint | Reference 1 shows the ink too faintly. Find better light and retake it. |

## Errors

| Status | Meaning | Reply |
|---|---|---|
| 403 | `POST /api/reset` without `X-Session` | `{"ok": false, "message": "Start over from the page."}` |
| 404 | A slot other than 1, 2 or 3 | `{"error": "slot must be 1, 2 or 3"}` |
| 408 | The photo did not arrive within 60 seconds | `{"ok": false, "message": "The photo took too long to arrive. Check the connection and try again."}` |
| 409 | No live session for the token | `{"ok": false, "expired": true, "message": "..."}`; start a new session |
| 503 | 16 uploads already arriving, 8 photos already waiting, or (reset) the server is full | `{"ok": false, "message": "..."}`; retry after a pause |
| 500 | Processing failed | `{"ok": false, "message": "Something went wrong with that photo on the server. Take it again."}` |

Photos are processed one at a time per server. A client should send the next photo after the
previous reply, and retry a 503 after a pause.
