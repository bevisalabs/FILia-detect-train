# OS, file-system and archive-level name/path tricks (beyond the generic list)

Research for the FILia rule engine (offline, read-only, deterministic). Researched 2026-12-17.

## Summary

Beyond generic metacharacters and Unicode spoofing, most real-world name/path abuse comes from the gap between the name as stored and the name as resolved: Windows Win32-to-NT normalisation (`\\?\`, `\\.\`, trailing-dot trimming, `::$DATA` / `::$INDEX_ALLOCATION` stream suffixes), lossy ANSI "Best-Fit" conversion (WorstFit, 2024-25: `¥`, `₩`, fullwidth `／＼＂` and the soft hyphen turn into `\`, `/`, `"` and `-`), case-insensitive or normalisation-insensitive lookups (NTFS, APFS, HFS+ ignorable code points, ext4 casefold), and archive extractors that write member names without resolving them (Zip Slip, absolute paths, tar symlink and hardlink escapes, ADS traversal in WinRAR CVE-2025-8088, file and folder sharing a name in CVE-2023-38831). A second group is "names that make the OS do something": DLL or EXE names that get loaded by search order when they sit next to a binary, shortcut and library files that start SMB/NTLM connections (CVE-2025-24054), `.desktop` and `.app` files dressed up as documents, autorun/desktop.ini, and container formats that lose Mark-of-the-Web (CVE-2025-0411). Most of these can be detected from the name alone by canonicalising it the way Windows, macOS or a cloud client would and comparing the result with sensitive names. A sizeable minority needs metadata: lstat type, reparse tags, link targets, nlink, mode bits, ADS list, archive headers. That list is at the end. One point matters for FILia itself: FIFOs, device nodes, cloud placeholders and symlink loops can hang the scanner, trigger downloads, or make it read outside the scan root. These should be handled defensively during traversal, not only reported.

Legend for **Ref** column: [V] = primary source opened during this research; [K] = well-known reference cited from prior knowledge, not re-opened in this session (the web-fetch budget ran out). Check every [K] entry before quoting it in user-facing explanations.

Severity scale: High = known exploitation path to code execution, credential leak or write outside the target; Med = evasion or confusion with a plausible attack use; Low = hygiene or informational (still useful for explaining duplicates).

Detection-rule IDs (R-xx) refer to the regex/logic appendix below. Regexes use Rust `regex` syntax and are meant to run on each path component unless marked "full path". Run them on the raw name and also on the canonical form C(name), defined in R-00.

## Table

| # | Platform | Mechanism | Example name/path | Effect | Reference | Detection rule | Severity | FP risk |
|---|---|---|---|---|---|---|---|---|
| 1 | Windows | Win32 DOS-device / NT prefixes inside a name, link target, or archive member (`\\?\`, `\\.\`, `\??\`, `\\?\GLOBALROOT`, `\\?\Volume{GUID}`) | member `\\?\C:\Windows\x.dll`; symlink target `\??\C:\` | `\\?\` turns off all Win32 parsing, so `..` and trailing-dot rules do not apply and MAX_PATH is bypassed. `\\.\` reaches devices. In a member name it means an absolute write. | [V] https://learn.microsoft.com/en-us/dotnet/standard/io/file-path-formats ; [V] https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file ; CWE-36 | R-01 on the full path, link targets and archive members | High (archive/link) / Med (plain name on Linux) | Very low |
| 2 | Windows/any | UNC path in an archive member, link target or shortcut target (`\\host\share`, `//host/share`, `\\?\UNC\`) | `\\203.0.113.5\s\a.dll` | Write to or read from a remote share; any access sends NTLM credentials | [V] file-path-formats (UNC); CWE-36; ATT&CK T1187 [K] | R-02 | High | Low |
| 3 | Windows | WebDAV-over-UNC markers | `\\evil.example@SSL@443\DavWWWRoot\x.exe` | Turns a "UNC" path into an outbound HTTP(S) WebDAV fetch; used for payload delivery and NTLM coercion over HTTP | [K] Microsoft WebClient/DAV redirector behaviour | R-03 on link and shortcut targets | Med | Low |
| 4 | Windows | Drive-letter or drive-relative member names (`C:x`, `C:\x`), including non-ASCII "drive letters" mapped with `subst` | member `C:..\..\x`, `ä:\x` | Treated as relative by naive checks but absolute (or drive-relative) on Windows. CVE-2019-1351 in git: non-letter `subst` drives escaped the worktree. | [V] https://openwall.com/lists/oss-security/2019/12/13/1 (CVE-2019-1351); [V] file-path-formats (drive-relative) | R-04 | High in archives, Low on disk | Low |
| 5 | Linux/macOS → Windows | Backslash inside a POSIX file name (any `\`, not only `..\`) | `foo\bar.txt`, `.git\hooks\post-checkout` | Splits into directories when copied, synced or served over SMB to Windows. CVE-2019-1354: git wrote such names and could write outside the worktree. | [V] oss-security 2019/12/13/1 (CVE-2019-1354) | R-05 (escalate if the name contains `\.git\` or `..`) | Med (High with `..`/`.git`) | Low (rare in real names) |
| 6 | Windows | Explicit default-stream suffix `::$DATA` (and `:name:$DATA`) | `report.asp::$DATA`, `x.exe::$DATA` | Same file as `report.asp`, but suffix and extension checks see a different string; the classic IIS source-disclosure and upload-filter bypass | [V] https://learn.microsoft.com/en-us/windows/win32/fileio/file-streams | R-06 | High in archive members and links; Med as a literal Linux name | Very low |
| 7 | Windows | Directory-stream suffix `::$INDEX_ALLOCATION` / `:$I30:$INDEX_ALLOCATION` | `.git::$INDEX_ALLOCATION\hooks\x` | Names the directory itself, so it creates or opens a directory while evading `.git` name checks (git CVE-2019-1352) | [V] file-streams ("DirName::$INDEX_ALLOCATION ... equivalent"); [V] oss-security 2019/12/13/1 (CVE-2019-1352) | R-06 | High | Very low |
| 8 | Windows | Other NTFS attribute-type suffixes and metafile names (`$BITMAP`, `$EA`, `$REPARSE_POINT`, `$ATTRIBUTE_LIST`, `$MFT`, `$Extend` ...) | `C:\:$i30:$bitmap`, `$MFT`, `\$Extend\$RmMetadata` | Opening such paths has crashed or corrupted NTFS (2021 `:$i30:$bitmap` bug). A file named like a metafile is a strong anomaly. | [V] file-streams (stream type syntax); [K] 2021 NTFS `$i30:$bitmap` corruption report (Jonas Lykkegaard, widely covered) | R-07 | Med | Very low |
| 9 | Windows (archive) | Alternate data streams with `..\` in archive members (WinRAR CVE-2025-8088) | `cv.docx:..\..\..\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Startup\Updater.lnk` | Extractor writes the "stream" through traversal into the Startup folder, giving persistence; decoy ADS entries hide the real ones | [V] https://www.eset.com/blog/en/research/update-winrar-tools-now-romcom-and-others-exploiting-zero-day-vulnerability/ ; CVE-2025-8088; CWE-22 | R-08 (`:` after the first char of a member name plus any `..` component); escalate on `Startup`, `%TEMP%`, `AppData` | High | Very low |
| 10 | Windows (archive) | File and folder with the same name and a trailing space (WinRAR CVE-2023-38831) | `poc.png ` (file) and `poc.png /poc.png .cmd` (dir) | Double-clicking the decoy makes ShellExecute fall back to the same-named `.cmd`; trailing space stripped on write | [V] https://blog.google/threat-analysis-group/government-backed-actors-exploiting-winrar-vulnerability/ ; CVE-2023-38831 | R-09: group members by C(name); flag file+dir collisions; High if the dir contains `^<base>\s*\.(cmd\|bat\|exe\|ps1\|vbs\|js)$` | High | Very low |
| 11 | any (archive) | Zip Slip: `..` components in member names (`/` or `\` separators) | `../../../../tmp/evil.sh`, `..\..\Windows\x.dll` | Extraction writes outside the target directory | [V] https://security.snyk.io/research/zip-slip-vulnerability ; CWE-22 | R-10 | High | Very low |
| 12 | any (archive) | Absolute member names | `/etc/cron.d/x`, `\Windows\x`, `C:/x` | Write to an absolute location (`tar -P`, naive extractors) | [V] Snyk Zip Slip; CWE-36 | R-11 | High | Very low |
| 13 | any (tar/zip/cpio) | Symlink member pointing outside, followed by a member written through it; hardlink member with `..` or an absolute linkname | `lnk -> /home/u/.ssh` then `lnk/authorized_keys` | Bypasses path checks, including Python `tarfile` `filter="data"` (CVE-2025-4517, -4138, -4330, 2025) and the older CVE-2007-4559 | [V] https://mail.python.org/archives/list/security-announce@python.org/thread/MAXIJJCUUMCL7ATZNDVEGGHUMQMUUKLG/ ; [V] https://cveawg.mitre.org/api/cve/CVE-2025-4517 ; CWE-59 | R-12 (needs archive headers) | High | Low |
| 14 | any (archive) | Duplicate member names (exact, or after canonicalisation: case, NFC, trailing dot/space, `\`→`/`) | `a.txt` twice; `Readme`/`README`; `x.pdf` and `x.pdf.` | Different tools show or extract different content (last wins vs first wins), which defeats review and scanning | CWE-178 [K]; related to CVE-2023-38831 [V] | R-09 | Med (High if one copy is executable) | Low (some legit tar appends) |
| 15 | any (ZIP) | Name disagreement inside one ZIP: local header vs central directory name, or Info-ZIP Unicode Path extra field (0x7075) vs the CP437/UTF-8 name | CD says `invoice.pdf`, LFH says `invoice.pdf.exe` | Viewer lists one name and extractor writes another, so it evades scanners | [K] PKWARE APPNOTE.TXT §4.4.17, §4.6.9 | R-13 (needs archive headers) | High | Very low |
| 16 | any (tar) | PAX `path=`/`linkpath=` or GNU `././@LongLink` overrides that differ from the ustar `name` | ustar `safe.txt`, pax `path=../../x` | Tools that ignore PAX see a safe name; GNU and bsdtar honour the override | [K] POSIX pax format (IEEE 1003.1 `pax`) | R-13 | High | Very low |
| 17 | Windows | Mark-of-the-Web loss through nested archives, homoglyph extension on the inner archive | `Документи.7z` → `Спiсок.doс` (Cyrillic с) → `x.url` | MotW not propagated (7-Zip < 24.09, CVE-2025-0411), so SmartScreen/Protected View is skipped | [V] https://www.trendmicro.com/en_us/research/25/a/cve-2025-0411-ukrainian-organizations-targeted.html ; ATT&CK T1553.005 [K] | R-14: archive-magic content under a non-archive extension (metadata) plus a mixed-script extension | High | Low |
| 18 | Windows | MotW-stripping containers | `invoice.iso`, `scan.img`, `doc.vhdx` in Downloads | Contents of mounted images historically had no MotW | ATT&CK T1553.005 [K] | R-15: container extension; escalate if it contains `.lnk/.js/.exe/.hta` | Med | Med (legit ISOs) |
| 19 | Windows | NTLM/SMB-coercing file types (`.library-ms`, `.searchConnector-ms`, `.url`, `.website`, `.lnk`, `.scf`, `desktop.ini`) | `xd.library-ms` in a ZIP | Explorer connects to an attacker UNC path on extract or browse; NTLMv2 hash leak (CVE-2025-24054, CVE-2024-43451) | [V] https://research.checkpoint.com/2025/cve-2025-24054-ntlm-exploit-in-the-wild/ ; ATT&CK T1187 [K] | R-16 by extension; R-02 if content is parsed | High (`.library-ms`, `.searchConnector-ms`, `.scf`) / Med (`.url`, `.lnk`) | Med for `.lnk`/`.url` (very common) |
| 20 | Windows (ANSI apps) | WorstFit "Best-Fit" path characters: `¥` U+00A5 → `\` (cp932), `₩` U+20A9 → `\` (cp949), fullwidth `／` U+FF0F, `＼` U+FF3C, `．` U+FF0E | `AAAA¥..¥..¥cuckoo.conf`, `．．／．．／win.ini` | ANSI (`-A` API, `main()` argv) programs see `..\`/`../`, which gives path traversal (Cuckoo, Excel examples) | [V] https://devco.re/blog/2025/01/09/worstfit-unveiling-hidden-transformers-in-windows-ansi/ | R-17 (High if best-fit-folded name contains a `..` component or separator) | High (with traversal) / Low (lone `¥`) | Med for `¥`/`₩` in JP/KR names (score only when combined with dots) |
| 21 | Windows (ANSI apps) | WorstFit argument characters: fullwidth quote U+FF02 → `"`, soft hyphen U+00AD → `-` (cp932/936/950), others | `＂ --exec＝...`, `\u00ADd allow_url_include=1` | Argument splitting or option injection when the name reaches an ANSI CLI (PHP-CGI CVE-2024-4577, Excel CVE-2024-49026, svn CVE-2024-45720, p4 CVE-2024-8067) | [V] devco.re WorstFit post | R-18 | High | Low |
| 22 | Windows/macOS/ext4-casefold | Unicode case-fold collisions beyond ASCII (e.g. Kelvin sign U+212A `K`, `ſ` U+017F, Turkish dotless/dotted i) | `\u212Aey.txt` vs `key.txt` | Two names that a case-insensitive FS treats as one: overwrites, wrong file opened, duplicate-looking pairs | [K] Linux ext4 casefold docs (utf8 casefold); git CVE-2024-32002 [V] for the case-insensitive class | R-19: group siblings by `NFD(full_casefold(name))` | Med | Low |
| 23 | macOS HFS+ | Default-ignorable code points ignored by HFS+ lookups | `.g\u200Cit/config`, `.git\u200D` | Resolves to `.git/config` on HFS+, bypassing name checks (git CVE-2014-9390) | [V] https://osv.dev/vulnerability/CVE-2014-9390 ; [V] rapid7 CVE-2014-9390 summary | R-00/R-20: strip ignorables then compare with the sensitive-name list. Escalates the generic invisible-char rule to High. | High (when it hits a sensitive name) | Very low |
| 24 | Windows/macOS | Sensitive-name equivalence: `.git` reached via `.GIT`, `git~1`, `.git.`, `.git `, `.git::$INDEX_ALLOCATION`, ignorables | `GIT~1/hooks/pre-commit` | Writes into repository metadata or config (CVE-2014-9390, CVE-2019-1352) | [V] osv CVE-2014-9390; [V] oss-security 2019/12/13/1 | R-20 | High | Very low |
| 25 | Win/macOS | Symlink and directory differing only in case (git CVE-2024-32002) | `A/modules/x` (dir) + `a` → `.git/` (symlink) | Case-insensitive FS writes through the symlink into `.git/hooks`, giving RCE on clone | [V] https://blog.github.com/open-source/git/securing-git-addressing-5-new-vulnerabilities/ | R-21 (metadata: symlink + case-fold sibling collision) | High | Very low |
| 26 | Windows | Reserved device names not on the usual list: `CONIN$`, `CONOUT$`, `CLOCK$`, `COM0`/`LPT0` (cloud lists) | `CONIN$.txt`, `LPT0` | Opens a console or device instead of a file; sync failures | [V] OneDrive restrictions (COM0/LPT0) https://support.microsoft.com/en-us/onedrive/restrictions-and-limitations-in-onedrive-and-sharepoint ; [K] CONIN$/CONOUT$ (CreateFile docs) | R-22 | Low–Med | Low |
| 27 | Any | Names made only of dots and/or spaces (other than `.`/`..`), e.g. `...`, ` `, `. .` | dir `...`, file ` ` | Hidden or unclickable in shells/Explorer (ATT&CK lists space-only names); on Windows they normalise to `.`/`..` or empty | [V] https://attack.mitre.org/techniques/T1564/001/ ; [V] file-path-formats (trim rules) | R-23 | Med | Very low |
| 28 | Linux/macOS | Dot-prefixed hidden files in unexpected places; macOS `UF_HIDDEN`, Windows `+h`/`+s` attributes | `/home/u/Downloads/.x/payload`, `.cache.sh` | Hidden from `ls`/Finder/Explorer | [V] ATT&CK T1564.001 | R-24 (name); hidden/system attributes and UF_HIDDEN need metadata | Low (Med for executable hidden files) | High for dotfiles in `$HOME` (allowlist common ones) |
| 29 | macOS | AppleDouble `._name` siblings, `__MACOSX/` in archives, `.DS_Store` | `._invoice.pdf`, `__MACOSX/._x` | Resource fork/xattr carriers. They look like duplicates or junk, can carry xattrs (quarantine) and leak original names (`.DS_Store` lists filenames). | [K] AppleSingle/AppleDouble format (RFC 1740) | R-25 | Low | Low (they are real artefacts; explain them) |
| 30 | Windows | Shell-metadata files: `desktop.ini`, `Thumbs.db`, `folder.htt`, `autorun.inf` | `X:\autorun.inf`, `desktop.ini` with `IconResource=\\host\x` | `autorun.inf` gives removable-media execution (legacy) or spreading. `desktop.ini` can set a CLSID or remote icon (NTLM leak). `folder.htt` is legacy Web-view script. | [K] ATT&CK T1091 (removable media); [V] OneDrive blocks `desktop.ini` | R-26 (escalate `autorun.inf` at a volume or archive root; `desktop.ini` whose content contains `\\` or CLSID) | Med (`autorun.inf`), Low others | Low |
| 31 | Windows | Shell-namespace "junction folder": directory named `Name.{CLSID}` | `Docs.{20D04FE0-3AEA-1069-A2D8-08002B30309D}` | Explorer hides the extension and renders a COM object (Recycle Bin, Control Panel); used to hide content or launch COM handlers | [K] Windows shell CLSID folder behaviour ("GodMode" folder) | R-27 | Med | Low (GodMode folders by power users) |
| 32 | Windows | DLL search-order hijack / side-loading: well-known hijackable DLL name next to an executable outside system dirs | `Downloads\setup\version.dll` beside `setup.exe` | The trusted EXE loads the attacker DLL | [V] https://attack.mitre.org/techniques/T1574/001/ ; [V] HijackLibs dataset https://github.com/wietze/hijacklibs (GPL-3.0, YAML) | R-28: DLL name in the hijack list AND a sibling `*.exe` AND parent not `%SystemRoot%`/`Program Files` | High | Med (some apps ship their own `version.dll`; check the sibling EXE is a known loader) |
| 33 | Windows | DLL redirection and manifest artefacts: `app.exe.local` folder, `app.exe.manifest`, `app.exe.config` beside an EXE | `Teams.exe.local\` | Forces loading DLLs from that folder (redirection) or rebinding assemblies | [V] ATT&CK T1574.001 (covers DLL redirection) | R-29 | Med | Low (`.config` is common for .NET; score `.local` higher) |
| 34 | Windows | Command/PATH search-order interception: system command names in a user or working folder | `cmd.exe`, `net.exe`, `git.exe`, `ls.bat`, `python.exe` in `Downloads\proj\` | `cmd`/`CreateProcess` search the current directory first, so the planted binary runs instead | [K] ATT&CK T1574.008 / T1574.007 | R-30 | Med | Med (portable tools, venv `python.exe` → allowlist known layouts) |
| 35 | Linux/macOS | PATH-shadowing names in user-writable dirs on `$PATH` or in a project folder: `sudo`, `ls`, `git`, `python3`, `ssh` (executable bit) | `~/bin/sudo`, `./node_modules/.bin/ls` | Shadowing of trusted commands, e.g. a fake `sudo` that captures passwords | [K] ATT&CK T1574.007 | R-31 (name + exec bit metadata) | Med | Med |
| 36 | Any (interpreters) | Module-shadowing files next to scripts: `json.py`, `os.py`, `typing.py`, `sitecustomize.py`, `usercustomize.py`, `.pth`; Node `node_modules` in Downloads | `Downloads/tool/json.py` | Interpreter loads the local file first (sys.path[0]) | [K] Python `site` docs (sitecustomize, .pth) | R-32 | Med (`sitecustomize.py`, `*.pth` High) | Med |
| 37 | macOS | `.app` bundle named like a document; script-only app without `Info.plist` (Gatekeeper bypass CVE-2021-30657, Shlayer) | `Patricks_Resume.app`, `Invoice.pdf.app` | Looks like a document but runs code; missing `Info.plist` skipped Gatekeeper | [V] https://objective-see.org/blog/blog_0x64.html | R-33 (name). Missing `Contents/Info.plist` with `Contents/MacOS/*` a script = metadata/content. | High | Low |
| 38 | macOS | Other macOS executable/launch types with doc-like names: `.command`, `.terminal`, `.tool`, `.scpt`, `.fileloc`, `.inetloc`, `.webloc`, `.pkg`, `.mpkg`, `.workflow` | `report.pdf.command` | Double-click runs a shell or opens a local/remote target | [K] Apple Launch Services types | R-34 | Med–High | Low |
| 39 | Linux | `.desktop` launcher posing as a document; autostart | `PROCUREMENT_..._COMPAC.pdf.desktop` | `Exec=` runs a downloader. `Icon=application-pdf` and `Name=` hide the extension. `X-GNOME-Autostart-enabled=true` gives persistence. | [V] https://cloudsek.com/blog/investigation-report-apt36-malware-campaign-using-desktop-entry-files-and-google-drive-payload-delivery ; ATT&CK T1547.013 [K] | R-35 (name). `.desktop` outside `applications/` and `autostart/` dirs is Med; with a doc-like inner extension it is High. | High | Low |
| 40 | Linux | AppImage/ELF or shell scripts with document extensions | `photo.jpg` (ELF magic), `cv.AppImage` | Executable disguised as data. Many file managers run it if `+x`. | [K] ATT&CK T1036.008 (masquerade file type) | R-36 (content magic + mode bits: metadata) | Med | Low |
| 41 | Linux/macOS | setuid/setgid or world-writable executables, especially with names that mimic system tools | `/home/u/.local/bin/passwd` with mode 4755 | Privilege escalation and persistence | [K] ATT&CK T1548.001 | R-37 (metadata: `mode & 0o6000`, `mode & 0o002`) | High (setuid outside system dirs) | Low |
| 42 | Any | Symlinks, junctions, mount points and other reparse points inside the scanned tree, with targets that are absolute, outside the root, to `/proc`, `/dev` or `\\?\Volume{}`, or that loop | `data -> /`, junction `backup` → `C:\Windows` | Scanner escapes the root or loops; a "duplicate" may be the same file; deletion via a link hits the target | CWE-59, CWE-61 [K]; [V] git CVE-2024-32021 (symlink → hardlink) | R-38 (metadata) | Med (report) / High for tool safety | Low |
| 43 | Any | Hardlinks (`nlink > 1`) and same `(dev, inode)` / NTFS file ID | two paths, one inode | Not a real duplicate (deleting one frees nothing). Can link a sensitive file into a user-visible tree (git CVE-2024-32020/32021). | [V] blog.github.com 5-vulns post | R-39 (metadata) | Low–Med | Very low |
| 44 | Linux | Special files in the tree: FIFO, socket, char/block device, `/proc`-like pseudo files, huge sparse files | `pipe` (FIFO), `zero` → `/dev/zero` | Opening a FIFO blocks forever. Reading a device or `/proc` gives endless data. A sparse 1 TB file costs a lot to hash. Can be used to DoS scanners. | CWE-400 [K] | R-40 (metadata, never open non-regular files) | Med (tool safety) | Very low |
| 45 | Windows / cloud | Cloud placeholders: OneDrive Files-On-Demand, Dropbox online-only, iCloud `.icloud` stubs | `Report.docx` with `RECALL_ON_DATA_ACCESS`; macOS `.Report.docx.icloud` | Reading content for hashing triggers a mass download. Placeholder stubs look like dotfiles or duplicates. | [K] Win32 `FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS` / `OFFLINE` | R-41 (attributes; `^\..+\.icloud$` by name) | Med (tool safety) | Very low |
| 46 | Cloud sync | OneDrive/SharePoint-illegal names and rewrites: `.lock`, `_vti_` anywhere, `~$` prefix, `desktop.ini`, `forms` at library root, leading/trailing spaces, `" * : < > ? / \ \|` | `_vti_cnf`, `~$budget.xlsx`, ` notes.txt` | Sync errors and silent renames (OneDrive "can rename files with invalid characters") produce divergent near-duplicates | [V] https://support.microsoft.com/en-us/onedrive/restrictions-and-limitations-in-onedrive-and-sharepoint | R-42 | Low | Low |
| 47 | Cloud sync | Conflict-copy and rename patterns: OneDrive `name-HOSTNAME.ext`, Dropbox `name (X's conflicted copy YYYY-MM-DD).ext`, Google Drive `name (1).ext` | `plan (Bob's conflicted copy 2025-03-01).docx` | Explains duplicates; can hide a tampered copy next to the original | [K] vendor help pages (Dropbox file-names page found, not opened) | R-43 | Low (info) | Low |
| 48 | SMB/macOS/Samba | Private-Use-Area remapping of NTFS-illegal characters (Services for Macintosh / Samba `vfs_fruit`/`catia`: U+F001–U+F0FF) | `a\uF022b` (shows as `a"b` on a Mac) | Same file shows different names on different clients; ends up as a PUA glyph after copying | [K] Samba `vfs_fruit` `fruit:encoding=private`, `vfs_catia` | R-44 | Low | Low |
| 49 | Windows | Path length and depth abuse: full path > 259 UTF-16 units, component > 255, extreme depth | 300-char nested folders created with `\\?\` | Explorer, AV and backup tools cannot open or delete it, so it becomes a hiding place | [V] naming-a-file (MAX_PATH 260, `\\?\` bypass) | R-45 | Med | Med (node_modules, Java trees) |
| 50 | Windows | Shortcut / internet-shortcut masquerade: `.lnk`, `.url` with doc-like base, padding; `.url` pointing to `file://` or UNC | `invoice.pdf.lnk`, `Docs.url` | SmartScreen bypass class (e.g. `.url` CVE-2024-21412, CVE-2023-36025) and NTLM leak | [K] MSRC CVE-2024-21412; [V] Check Point (`.url` → CVE-2024-43451) | R-46 | High | Low |
| 51 | Windows → Linux | `:Zone.Identifier` turned into a literal file name (copies from NTFS via WSL, some Samba/rsync setups) | `setup.exe:Zone.Identifier` | Usually harmless. It shows where the file came from (MotW) and looks like an ADS name. | [V] file-streams (stream syntax) | R-47 | Low (info) | Low |
| 52 | Office/LibreOffice | Lock and owner files | `~$report.docx`, `.~lock.report.odt#` | Not duplicates; small stubs with user names (privacy) | [V] OneDrive (blocks `~$`); [K] LibreOffice lock file | R-48 | Low (info) | Very low |
| 53 | Any (archive) | Degenerate member names: empty, `.`, `/`, a trailing `/` on a non-directory, embedded NUL, member name ending in `..` | `foo/..`, `\0`, `` | Extractors disagree; NUL truncation in C-based tools gives a different name | CWE-158 [K] | R-49 | Med | Very low |

## Detection rule appendix (Rust `regex` syntax, case-insensitive where `(?i)`)

```text
R-00  Canonicalisation C(name), used by several rules:
      1. NFC; 2. strip Default_Ignorable_Code_Point chars (incl. U+200B-U+200F, U+202A-U+202E,
      U+2060-U+206F, U+FEFF, U+00AD, U+034F, U+180E); 3. strip ADS suffix: remove /:(?:[^:\\/]*)(?::\$[A-Z_]+)?$/i
      when the rest is non-empty; 4. trim trailing [ .]+ (Win32 trim); 5. full Unicode case fold;
      6. WorstFit fold (R-17 table); 7. map '\' -> '/'.
      Also compute the 8.3 alias candidate: /^([^.~]{1,6})~\d+(\.[^.]{0,3})?$/ means "short name of a <prefix>* name".

R-01  (?i)^(?:\\\\|//)[?.](?:\\|/)|^\\\?\?\\|(?i)\\\\\?\\(?:GLOBALROOT|Volume\{[0-9a-f-]{36}\}|UNC\\)
R-02  ^(?:\\\\|//)(?!\?|\.)[^\\/]+[\\/][^\\/]+      ; also (?i)^\\\\\?\\UNC\\ ; also (?i)^file://[^/]
R-03  (?i)@SSL(?:@\d+)?[\\/]|[\\/]DavWWWRoot(?:[\\/]|$)|@\d+[\\/]DavWWWRoot
R-04  ^[^\\/:]:(?:[^\\/]|[\\/]|$)            ; flag if first char is not [A-Za-z] -> High (CVE-2019-1351)
R-05  POSIX name contains '\' ; escalate if (?i)(^|\\)\.\.(\\|$)|(^|\\)\.git(\\|$)
R-06  (?i):(?:[^:\\/]*):\$(?:DATA|INDEX_ALLOCATION)$|(?i)::\$(?:DATA|INDEX_ALLOCATION)\b|(?i):\$I30(?::|$)
R-07  (?i):\$(?:BITMAP|EA|EA_INFORMATION|REPARSE_POINT|OBJECT_ID|ATTRIBUTE_LIST|SECURITY_DESCRIPTOR|
          VOLUME_NAME|VOLUME_INFORMATION|FILE_NAME|STANDARD_INFORMATION|LOGGED_UTILITY_STREAM|PROPERTY_SET)\b
      component (?i)^\$(?:MFT|MFTMirr|LogFile|Volume|AttrDef|Bitmap|Boot|BadClus|Secure|UpCase|Extend|Quota|ObjId|Reparse|RmMetadata|TxfLog|Txf|Tops|TxfLog\.blf)$
R-08  archive member: index_of(':') > 1 (not a drive letter) AND any component of the part after ':' (split [\\/]) == ".."
      escalate: (?i)\\(Start Menu\\Programs\\Startup|AppData|Temp)\\
R-09  group archive members (or directory siblings) by C(name); flag groups > 1.
      CVE-2023-38831 shape: file F and dir D with C(F)==C(D) AND raw F or D ends with ' ' ; High if D contains
      ^<escaped base of F>\s*\.(?i:cmd|bat|exe|com|ps1|vbs|js|jse|wsf|hta|scr|pif|lnk)$
R-10  split member name on [\\/]; any component == ".." (also after C(): "．．", "¥.." variants via R-17)
R-11  ^(?:/|\\|[A-Za-z]:|\\\\)
R-12  tar/zip/cpio symlink or hardlink member: linkname absolute (R-11) or resolves outside the root
      (lexically resolve dirname(member)/linkname); any later member whose path prefix equals a symlink member -> High.
R-13  ZIP: LFH name != CD name; or extra field 0x7075 present and its UTF-8 name != decoded name; or general-purpose
      bit 11 (UTF-8) set but name not valid UTF-8. TAR: pax path/linkpath or GNU LongName != ustar name (apply R-10/R-11 to all).
R-14  content magic is an archive (PK\x03\x04, 7z\xBC\xAF\x27\x1C, Rar!\x1A\x07, \x1F\x8B, ustar at 257) while the
      extension is not an archive extension; escalate if the extension mixes scripts (any non-Latin letter in the extension).
R-15  (?i)\.(iso|img|vhd|vhdx|udf)$  ; escalate if it contains (?i)\.(lnk|js|jse|vbs|wsf|hta|exe|scr|bat|cmd|dll|url)$
R-16  (?i)\.(library-ms|searchconnector-ms|scf)$ -> High ; (?i)\.(url|website|lnk)$ -> Med ; (?i)^desktop\.ini$ -> see R-26
R-17  WorstFit fold table (apply before traversal/separator checks):
      U+00A5 ¥ -> '\'   U+20A9 ₩ -> '\'   U+FF3C ＼ -> '\'   U+FF0F ／ -> '/'   U+FF0E ． -> '.'
      U+FF02 ＂ -> '"'   U+FF07 ＇ -> '\''  U+00AD soft hyphen -> '-'   U+FF0D － -> '-'   U+FF1A ： -> ':'
      U+FF1C ＜ -> '<'   U+FF1E ＞ -> '>'   U+FF5C ｜ -> '|'   U+FF0A ＊ -> '*'   U+FF1F ？ -> '?'
      Flag High if fold(name) contains a ".." component, '\' or '/', or (R-01/R-06) matches and raw does not.
      Regex for the presence test: [\u{00A5}\u{20A9}\u{FF3C}\u{FF0F}\u{FF0E}\u{FF02}\u{FF07}\u{00AD}\u{FF0D}\u{FF1A}\u{FF1C}\u{FF1E}\u{FF5C}\u{FF0A}\u{FF1F}]
R-18  ^[\u{00AD}\u{FF0D}\u{2010}-\u{2015}\u{2212}]  (leading hyphen-like -> becomes '-'/option) ; [\u{FF02}\u{FF07}] anywhere -> High
R-19  among siblings: key = NFD(full_casefold(NFC(name))) ; key equal but raw differs only in non-ASCII -> flag
      (special-case U+212A KELVIN, U+212B ANGSTROM, U+017F LONG S, U+0130/U+0131 Turkish I, U+00DF/ẞ).
R-20  sensitive list S = {.git, .gitmodules, .gitattributes, .hg, .svn, .ssh, authorized_keys, .bashrc, .profile,
      .zshrc, desktop.ini, autorun.inf, web.config, .htaccess}. Flag High if C(name) ∈ S and raw != C(name)
      (i.e. reached only via case, ignorables, trailing dot/space, ADS suffix or WorstFit). 8.3: (?i)^git~\d+$ -> High.
R-21  metadata: symlink S and sibling dir/file X with casefold(S)==casefold(X), S != X -> High; symlink target C() ∈ S -> High.
R-22  (?i)^(?:CONIN\$|CONOUT\$|CLOCK\$|COM0|LPT0)(?:\..*)?$
R-23  ^[ .]+$ and name not in {".", ".."}  ; also ^\s+$ (any Unicode whitespace incl. U+3000, U+00A0)
R-24  ^\.[^.] ; raise if mode has any x bit or magic is ELF/Mach-O/#!; allowlist common dotfiles/dirs.
R-25  ^\._.+ | ^__MACOSX$ | ^\.DS_Store$ | ^\.(Spotlight-V100|Trashes|fseventsd|TemporaryItems|DocumentRevisions-V100)$
R-26  (?i)^(desktop\.ini|thumbs\.db|ehthumbs\.db|folder\.htt|autorun\.inf|\$RECYCLE\.BIN|System Volume Information)$
      escalate autorun.inf at depth 0 of a volume/archive; desktop.ini content (?i)(IconResource|IconFile|CLSID|URL)\s*=\s*\\\\
R-27  (?i)\.\{[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\}$   (on directories)
R-28  (?i)^(version|dbghelp|dbgcore|winmm|uxtheme|dwmapi|cryptbase|cryptsp|wtsapi32|userenv|msimg32|winhttp|wininet|
          iphlpapi|netapi32|profapi|secur32|sspicli|dpapi|propsys|mpr|wsock32|ws2_32|cscapi|edputil|textshaping|
          ntmarta|xmllite|libcurl|python3\d*|vcruntime140|msvcp140|d3d11|dxgi|oleacc|duser|cabinet|apphelp)\.dll$
      AND sibling (?i)\.exe$ AND parent not under %SystemRoot%, %ProgramFiles%, %ProgramFiles(x86)%, WinSxS.
      Replace the inline list with the HijackLibs YAML export at build time (GPL-3.0: ship data separately or re-derive).
R-29  (?i)\.exe\.local$ (dir or file) -> Med ; (?i)\.(exe|dll)\.manifest$ next to the binary -> Low
R-30  outside system dirs: (?i)^(cmd|powershell|pwsh|conhost|net|net1|where|whoami|tasklist|taskkill|reg|regsvr32|
          rundll32|mshta|wscript|cscript|certutil|bitsadmin|schtasks|sc|explorer|svchost|lsass|csrss|winlogon|
          services|git|python|node|curl|ssh)\.(exe|com|bat|cmd|ps1)$ ; also ^(ls|cat|dir|cd|sudo)\.(bat|cmd)$
R-31  executable bit AND (?i)^(sudo|su|passwd|ssh|scp|git|ls|ps|top|python3?|bash|sh|zsh|curl|wget|apt|yum|dnf|brew|login)$
      AND parent is user-writable and not /usr/bin, /bin, /usr/sbin, /sbin, /opt/homebrew/bin, /usr/local/bin.
R-32  (?i)^(sitecustomize|usercustomize)\.py$|\.pth$ -> High ; ^(os|json|typing|re|subprocess|socket|ssl|random|
      base64|requests|urllib3)\.py$ next to other *.py outside site-packages -> Med
R-33  directory (?i)\.app$ whose stem matches (?i)(\.(pdf|docx?|xlsx?|pptx?|rtf|txt|jpe?g|png|zip)$|resume|invoice|cv)
      ; missing Contents/Info.plist while Contents/MacOS/* exists -> High (metadata)
R-34  (?i)\.(command|terminal|tool|scpt|scptd|fileloc|inetloc|webloc|pkg|mpkg|workflow|osax)$ ;
      High if stem has a document extension (?i)\.(pdf|docx?|xlsx?|jpe?g|png|txt)$
R-35  (?i)\.desktop$ ; High if stem matches (?i)\.(pdf|docx?|xlsx?|pptx?|jpe?g|png|txt|zip)$ ;
      Med if parent is not */applications/* or */autostart/* ; content: Exec= with (curl|wget|base64|xxd|/tmp)
R-36  ELF (\x7fELF), Mach-O (\xFE\xED\xFA\xCE/\xCF\xFA\xED\xFE/\xCA\xFE\xBA\xBE), PE (MZ) or "#!" magic while the
      extension is a document/media extension -> High ; (?i)\.appimage$ outside ~/Applications -> Low
R-37  S_ISREG && (mode & 0o6000) != 0 outside /usr, /bin, /sbin, /opt, /snap -> High ; (mode & 0o002) on executables -> Med
R-38  lstat: symlink / junction / mount point / other reparse tag; target absolute, outside scan root, under /proc|/dev|/sys,
      or loop (visited (dev,ino) set) -> report; never follow by default.
R-39  nlink > 1 or identical (dev, ino) / (volume serial, FileId) -> mark "same file, not duplicate".
R-40  S_ISFIFO|S_ISSOCK|S_ISCHR|S_ISBLK -> report, never open; st_blocks*512 << st_size -> "sparse".
R-41  Windows attributes FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS (0x400000), RECALL_ON_OPEN (0x40000), OFFLINE (0x1000)
      -> do not read content by default; name (?i)^\..+\.icloud$ -> iCloud placeholder.
R-42  (?i)^\.lock$|_vti_|^~\$|^desktop\.ini$|^forms$ (root only)|^\s|\s$|["*:<>?/\\|]
R-43  (?i)\((?:[^()]*'s )?conflicted copy(?: \d{4}-\d{2}-\d{2})?\)|(?i)-(?:DESKTOP|LAPTOP)-[A-Z0-9]{6,}(?:-\d+)?\.[^.]+$|\s\(\d+\)\.[^.]+$
R-44  [\u{F001}-\u{F0FF}]
R-45  full path length in UTF-16 units >= 260 (>= 248 for directories), any component > 255 UTF-16 units
      (or > 255 bytes on ext4/XFS), depth > 64 (configurable).
R-46  (?i)\.(lnk|url|website)$ AND stem matches a document extension or padding (already-covered double-ext rule);
      .url content (?i)^URL=(file:|\\\\) -> High
R-47  (?i):Zone\.Identifier$ as a literal name -> Info ("MotW sidecar from Windows")
R-48  ^~\$ | ^\.~lock\..+#$
R-49  member name == "" | "." | ends with "/.." | contains \0 | ends with '/' but has data
```

## Checks that need metadata instead of (or as well as) the name

- **lstat file type**: symlink, junction or mount point, FIFO, socket, device, directory vs file (rows 10, 25, 42, 44). Required for safe traversal: never follow links or open non-regular files by default.
- **Link targets** (readlink, or the `FSCTL_GET_REPARSE_POINT` reparse buffer on Windows): absolute targets, outside the root, to `/proc` or `/dev`, loops, and case-only collisions with siblings (rows 25, 42).
- **Inode / FileId and nlink**: hardlinks, so the same file is not reported as a duplicate (row 43).
- **Mode bits**: setuid/setgid, world-writable, executable bit for PATH shadowing and hidden executables (rows 28, 35, 40, 41).
- **Windows attributes**: Hidden, System, ReparsePoint, Offline, RecallOnDataAccess/RecallOnOpen (cloud placeholders), 8.3 short-name existence via `GetShortPathNameW` (rows 28, 45). Reading these needs only `GetFileAttributesExW` / `FindFirstFileExW`, which is read-only and does not hydrate placeholders.
- **ADS enumeration** (`FindFirstStreamW`): `Zone.Identifier` (MotW present or lost), unexpected named streams (rows 6–9, 17, 51).
- **macOS flags and xattrs**: `UF_HIDDEN` (chflags), `com.apple.quarantine` (Gatekeeper/MotW equivalent), bundle structure (`Contents/Info.plist`) (rows 28, 37).
- **Content magic bytes** (first ~512 bytes only): archive-in-disguise, ELF/PE/Mach-O under document extensions, `.desktop` `Exec=`, `.url` `URL=`, `desktop.ini` `IconResource=` (rows 14, 17, 19, 30, 36, 39, 40, 50).
- **Archive headers**, which need parsing (read-only) but are not file-system metadata: ZIP local vs central names, the 0x7075 Unicode-path field, the UTF-8 flag, tar typeflag, linkname and PAX overrides, member ordering for symlink-then-write (rows 9–16, 53).
- **Scan context**: sibling listing (DLL next to EXE, case-fold and canonical collisions, R-09/R-19/R-28), whether the parent is a system dir, volume root or `$PATH` entry, and path depth/length (rows 32–36, 49).

Name-only rules (cheap, run first): R-01 to R-08, R-10, R-11, R-15 to R-20, R-22 to R-27, R-29, R-30, R-32 to R-35, R-42 to R-49.
