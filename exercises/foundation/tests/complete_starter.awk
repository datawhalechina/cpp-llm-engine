# Fill only marked TODOs, preserving all supplied declarations and checks.
/TODO: fq[0-9][0-9]-/ {
  split($0, parts, "TODO: ")
  split(parts[2], words, " ")
  tag = words[1]
  sub(/:$/, "", tag)
  path = fixtures "/" tag ".inc"
  lines = 0
  while ((status = getline body < path) > 0) { print body; ++lines }
  close(path)
  if (status < 0 || lines == 0) { invalid = 1; exit 1 }
  ++replaced
  next
}
/throw.*请完成/ { next }
{ print }
END { if (invalid || replaced == 0) exit 1 }
