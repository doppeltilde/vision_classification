package main

import "base:runtime"
import "core:c"
import "core:encoding/json"
import "core:fmt"
import "vendor:curl"

Write_Data :: struct {
	data: ^[dynamic]u8,
	ctx:  runtime.Context,
}

write_callback :: proc "c" (ptr: rawptr, size, count: c.size_t, userdata: rawptr) -> c.size_t {
	w := (^Write_Data)(userdata)
	context = w.ctx
	n := int(size * count)
	old := len(w.data^)
	if resize(w.data, old + n) != nil do return 0
	copy(w.data^[old:], ([^]u8)(ptr)[:n])
	return c.size_t(n)
}

download :: proc(url: cstring, out: ^[dynamic]u8) -> curl.code {
	h := curl.easy_init()
	if h == nil do return .E_FAILED_INIT
	defer curl.easy_cleanup(h)

	w := Write_Data{out, context}
	curl.easy_setopt(h, .URL, url) or_return
	curl.easy_setopt(h, .USERAGENT, cstring("odin-curl/1.0")) or_return
	curl.easy_setopt(h, .WRITEFUNCTION, write_callback) or_return
	curl.easy_setopt(h, .WRITEDATA, &w) or_return
	curl.easy_setopt(h, .FOLLOWLOCATION, c.long(1)) or_return
	return curl.easy_perform(h)
}

upload :: proc(image: []u8, response: ^[dynamic]u8) -> (status: c.long, code: curl.code) {
	h := curl.easy_init()
	if h == nil do return 0, .E_FAILED_INIT
	defer curl.easy_cleanup(h)

	mime := curl.mime_init(h)
	defer curl.mime_free(mime)
	part := curl.mime_addpart(mime)
	curl.mime_name(part, "file") or_return
	curl.mime_filename(part, "example.jpg") or_return
	curl.mime_type(part, "image/jpeg") or_return
	curl.mime_data(part, raw_data(image), c.size_t(len(image))) or_return

	headers := curl.slist_append(nil, "Accept: application/json")
	headers = curl.slist_append(headers, "X-API-Key: example")
	defer curl.slist_free_all(headers)

	w := Write_Data{response, context}
	url := cstring(
		"http://localhost:8000/api/classify?label=high&score_threshold=0.1&every_n_frame=3",
	)
	curl.easy_setopt(h, .URL, url) or_return
	curl.easy_setopt(h, .HTTPHEADER, headers) or_return
	curl.easy_setopt(h, .MIMEPOST, mime) or_return
	curl.easy_setopt(h, .WRITEFUNCTION, write_callback) or_return
	curl.easy_setopt(h, .WRITEDATA, &w) or_return
	curl.easy_perform(h) or_return

	curl.easy_getinfo(h, .RESPONSE_CODE, &status)
	return status, .E_OK
}

pretty_print :: proc(data: []u8) {
	value, perr := json.parse(data)
	if perr != .None {
		fmt.println(string(data))
		return
	}
	defer json.destroy_value(value)
	pretty, merr := json.marshal(value, {pretty = true, use_spaces = true, spaces = 2})
	if merr != nil {
		fmt.println(string(data))
		return
	}
	defer delete(pretty)
	fmt.println(string(pretty))
}

main :: proc() {
	curl.global_init(curl.GLOBAL_DEFAULT)
	defer curl.global_cleanup()

	image, response: [dynamic]u8
	defer delete(image)
	defer delete(response)

	if code := download(
		"https://www.akc.org/wp-content/uploads/2017/11/Greyhound-running.jpg",
		&image,
	); code != .E_OK {
		fmt.println("Download failed:", curl.easy_strerror(code))
		return
	}

	status, code := upload(image[:], &response)
	if code != .E_OK {
		fmt.println("Request failed:", curl.easy_strerror(code))
		return
	}

	fmt.println("HTTP status:", status)
	if status == 200 {
		pretty_print(response[:])
	} else {
		fmt.println(string(response[:]))
	}
}
