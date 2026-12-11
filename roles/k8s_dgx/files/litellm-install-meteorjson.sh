#!/bin/sh
# initContainer: installs meteorjson as an orjson replacement into $MJ_TARGET (PYTHONPATH of the main container).
# On failure $MJ_TARGET stays empty and the image's orjson remains active; the pod starts anyway.
state=$(python3 -c 'import orjson; print("meteorjson" if orjson.__name__ == "meteorjson" else orjson.__version__)' 2>/dev/null)
case "$state" in
  "") echo "orjson not in the image, meteorjson not needed"; exit 0 ;;
  meteorjson) echo "image already loads orjson as meteorjson"; exit 0 ;;
esac
echo "orjson $state in the image, installing $MJ_PACKAGES"
python3 -m ensurepip --upgrade >/dev/null &&
python3 -m pip install --quiet --disable-pip-version-check --no-deps --target "$MJ_TARGET" $MJ_PACKAGES &&
ln -sfn _meteorjson_orjson/orjson "$MJ_TARGET/orjson" &&
PYTHONPATH="$MJ_TARGET" python3 -c 'import orjson, meteorjson; assert orjson is meteorjson; assert orjson.loads(orjson.dumps({"a": [1, "b"]})) == {"a": [1, "b"]}' &&
echo "meteorjson active: $MJ_PACKAGES" && exit 0
echo "WARN: meteorjson not installed, the image's orjson remains active" >&2
find "$MJ_TARGET" -mindepth 1 -delete
exit 0
