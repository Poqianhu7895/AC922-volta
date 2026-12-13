set pagination off
set confirm off
break ninfer::serve::matches_bearer_credential
commands
  silent
  printf "=== HIT ===\n"
  printf "r3=%d r4=%p r5=%d r6=%p\n", $r3, $r4, $r5, $r6
  x/s $r4
  x/s $r6
  detach
  quit
end
continue
