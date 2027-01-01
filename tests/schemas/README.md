# Official schemas, for the tests only

These files are not part of OmniOCR, and its MIT licence does not cover them. They are unchanged copies, used only by
`tests/test_export_schemas.py`, and they are not in the installed package.

| File | Source | Licence | SHA-256 |
|---|---|---|---|
| `alto-4-4.xsd` | <https://github.com/altoxml/schema/blob/1a67f01c3689e5ff4b1714c4395b9fdcf668d93b/v4/alto-4-4.xsd>, ALTO Editorial Board | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), stated at the top of the file | `2d1ba4b0ce268c4ed763f718cfb9b1ab67ac952caf5bcffa5fc314179cb0866b` |
| `pagecontent.xsd` (2019-07-15) | <https://github.com/PRImA-Research-Lab/PAGE-XML/blob/d571489d61e2fb63be16bcf3b7ac6f0a6dbaf4df/PAGE-release/gts/pagecontent/2019-07-15/pagecontent.xsd>, PRImA Research Lab | Apache 2.0, in `LICENSE-PAGE.txt` | `5d7da5af5f5e06d3b9cd1e78b407ffca1862f78ad9823ed89c302fb6409932d5` |

`alto-4-4.xsd` imports `xlink.xsd` from the Library of Congress. That file is not here: the test uses a small stand-in,
because the ALTO export writes no links.
